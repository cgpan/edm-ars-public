"""The one arXiv client this project uses.

arXiv's terms of use ask for at most one request every three seconds, over
one connection at a time. The inline client this replaces slept 1.0 s between
queries in src/agents/problem_formulator.py, which is both too fast and
per-process: two concurrent runs each stayed under their own idea of the
limit while collectively exceeding it. It also swallowed every HTTP error
with a continue, returned an empty list, and let the pipeline report a
literature search that never happened.

This module fixes the three things the audit named:

* the rate limit is enforced ACROSS PROCESSES, by taking a lock in the cache
  directory and sleeping until three seconds have passed since the last
  request any process made through that cache;
* results are CACHED ON DISK, keyed by query and result count, so re-running
  a study does not re-ask the same question;
* failures are LOUD. A request is retried with backoff and, when it still
  fails, raises ArxivError. The caller decides whether that is fatal, but it
  can only decide because it was told.

Parsing lives in parse_atom, a pure function, so the XML handling is testable
without a network.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import requests

#: arXiv asks for one request every three seconds. This is a hard floor; the
#: configuration can only raise it.
MIN_INTERVAL_S = 3.0

ARXIV_API_URL = "http://export.arxiv.org/api/query"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

#: 2401.12345v2 and 2401.12345 are the same paper. Every downstream consumer
#: (dedup, citation keys, BibTeX) wants the unversioned id.
_VERSION_SUFFIX = re.compile(r"v\d+$")


class ArxivError(RuntimeError):
    """An arXiv request failed after every retry."""


@dataclass(frozen=True)
class ArxivConfig:
    """Resolved arXiv settings. Constructor defaults are the shipped ones."""

    enabled: bool = True
    max_results_per_query: int = 10
    min_interval_s: float = MIN_INTERVAL_S
    cache_dir: str = ".cache/arxiv"
    cache_ttl_s: float = 7 * 24 * 3600
    timeout_s: float = 20.0
    max_attempts: int = 3
    backoff_base_s: float = 2.0
    abstract_chars: int = 1200
    fail_on_error: bool = False
    user_agent: str = "EDM-ARS/5.0 (automated research system)"

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> ArxivConfig:
        block = (config or {}).get("arxiv") or {}
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in block.items() if k in known and v is not None}
        # The environment variable WINS over the config file, deliberately.
        # The test suite sets it to a scratch directory per test: without
        # that, one test's cached response is served to the next as if it
        # had been fetched, and the three-second floor shared through the
        # cache stamp turns every test into a 3-second test.
        env_cache = os.environ.get("EDM_ARS_CACHE_DIR")
        if env_cache:
            kwargs["cache_dir"] = env_cache
        elif "cache_dir" not in kwargs:
            kwargs["cache_dir"] = cls.cache_dir
        # A configured interval below the terms-of-use floor is raised, never
        # honoured: the floor is not an operator preference.
        if "min_interval_s" in kwargs:
            kwargs["min_interval_s"] = max(float(kwargs["min_interval_s"]), MIN_INTERVAL_S)
        return cls(**kwargs)


@dataclass
class ArxivStats:
    hits: int = 0
    misses: int = 0
    requests: int = 0
    errors: int = 0
    waits_s: float = 0.0
    error_messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "requests": self.requests,
            "errors": self.errors,
            "waits_s": round(self.waits_s, 3),
            "error_messages": list(self.error_messages),
        }


def strip_version(arxiv_id: str) -> str:
    """2401.12345v2 -> 2401.12345; anything else unchanged."""
    return _VERSION_SUFFIX.sub("", (arxiv_id or "").strip())


def to_search_query(query: str) -> str:
    """Spell a keyword query as an arXiv field query.

    'all:word1 word2' applies the all: prefix to the first word only; arXiv
    then treats the bare words as default-field terms. Every term gets the
    prefix here, which is what 'search all fields for all of these words'
    is meant to say.
    """
    terms = [t for t in (query or "").split() if t]
    if not terms:
        return ""
    return " ".join("all:" + term for term in terms)


def parse_atom(xml_text: str, abstract_chars: int = 1200) -> list[dict[str, Any]]:
    """Parse an arXiv Atom response into the pipeline's paper schema.

    paperId is 'arxiv:<unversioned id>'. The version suffix is dropped
    because 2401.12345v1 and 2401.12345v2 are one paper, and keying on the
    versioned string put them in the pool twice and in the bibliography
    twice.
    """
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        id_url = entry.findtext("atom:id", "", _ATOM_NS) or ""
        arxiv_id = strip_version(id_url.rsplit("/", 1)[-1] if id_url else "")
        if not arxiv_id:
            continue
        # Collapse runs of whitespace: an Atom <title> is wrapped in the feed,
        # so the raw text carries the XML's line breaks and indentation.
        title = re.sub(
            r"\s+", " ", entry.findtext("atom:title", "", _ATOM_NS) or ""
        ).strip()
        summary = re.sub(
            r"\s+", " ", entry.findtext("atom:summary", "", _ATOM_NS) or ""
        ).strip()
        authors = [
            (a.findtext("atom:name", "", _ATOM_NS) or "")
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        published = entry.findtext("atom:published", "", _ATOM_NS) or ""
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        papers.append(
            {
                "paperId": "arxiv:" + arxiv_id,
                "title": title,
                "authors": authors,
                "year": year,
                "abstract": summary[:abstract_chars],
                "source": "arxiv",
                "url": "https://arxiv.org/abs/" + arxiv_id,
            }
        )
    return papers


class _FileLock:
    """A cross-process lock built only from os.open(O_CREAT|O_EXCL).

    fcntl and msvcrt are platform-specific and this project runs on both; an
    exclusive-create lock file is portable and good enough for the job, which
    is to serialise requests to one API. A lock older than stale_after_s is
    broken, so a killed process cannot wedge the client forever.
    """

    def __init__(self, path: str, stale_after_s: float = 60.0) -> None:
        self.path = path
        self.stale_after_s = stale_after_s

    def __enter__(self) -> _FileLock:
        deadline = time.time() + self.stale_after_s * 2
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(self.path)
                except OSError:
                    age = 0.0
                if age > self.stale_after_s:
                    try:
                        os.remove(self.path)
                    except OSError:
                        pass
                    continue
                if time.time() > deadline:
                    raise ArxivError(
                        "could not acquire the arXiv rate-limit lock at "
                        + self.path
                        + " within "
                        + str(int(self.stale_after_s * 2))
                        + "s; another process is holding it"
                    )
                time.sleep(0.1)

    def __exit__(self, *exc: object) -> None:
        try:
            os.remove(self.path)
        except OSError:
            pass


class ArxivClient:
    """Rate-limited, cached, loud arXiv search."""

    #: Resolved at construction, not captured at import, so a test can
    #: substitute them without patching the stdlib time module for the whole
    #: process. Production never touches these.
    CLOCK: Callable[[], float] = staticmethod(time.time)  # type: ignore[assignment]
    SLEEP: Callable[[float], None] = staticmethod(time.sleep)  # type: ignore[assignment]

    def __init__(
        self,
        config: ArxivConfig | None = None,
        *,
        session: Any = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or ArxivConfig()
        self.session = session if session is not None else requests
        self._clock = clock or ArxivClient.CLOCK
        self._sleep = sleep or ArxivClient.SLEEP
        self._log = log or (lambda message: None)
        self.stats = ArxivStats()
        os.makedirs(self.config.cache_dir, exist_ok=True)

    # -- cache ---------------------------------------------------------
    def _cache_key(self, query: str, max_results: int) -> str:
        raw = "v1|" + query + "|" + str(max_results) + "|" + str(self.config.abstract_chars)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _cache_path(self, key: str) -> str:
        return os.path.join(self.config.cache_dir, key + ".json")

    def _read_cache(self, key: str) -> list[dict[str, Any]] | None:
        path = self._cache_path(key)
        try:
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        age = self._clock() - float(payload.get("stored_at", 0))
        if age > self.config.cache_ttl_s:
            return None
        papers = payload.get("papers")
        return papers if isinstance(papers, list) else None

    def _write_cache(self, key: str, papers: list[dict[str, Any]]) -> None:
        path = self._cache_path(key)
        payload = {"stored_at": self._clock(), "papers": papers}
        fd, tmp = tempfile.mkstemp(dir=self.config.cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp, path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    # -- rate limit ----------------------------------------------------
    def _wait_for_slot(self) -> None:
        """Block until the three-second floor has passed, across processes."""
        lock_path = os.path.join(self.config.cache_dir, "rate.lock")
        stamp_path = os.path.join(self.config.cache_dir, "last_request.json")
        with _FileLock(lock_path):
            last = 0.0
            try:
                with open(stamp_path, encoding="utf-8") as fh:
                    last = float(json.load(fh).get("at", 0.0))
            except (OSError, ValueError, json.JSONDecodeError):
                last = 0.0
            wait = last + self.config.min_interval_s - self._clock()
            if wait > 0:
                self.stats.waits_s += wait
                self._log("arXiv rate limit: waiting " + format(wait, ".1f") + "s")
                self._sleep(wait)
            try:
                with open(stamp_path, "w", encoding="utf-8") as fh:
                    json.dump({"at": self._clock()}, fh)
            except OSError:
                pass

    # -- search --------------------------------------------------------
    def search(self, query: str, max_results: int | None = None) -> list[dict[str, Any]]:
        """Return papers for *query*, from cache when possible.

        Raises ArxivError when every attempt fails. It never returns [] to
        mean "this went wrong".
        """
        n = int(max_results if max_results is not None else self.config.max_results_per_query)
        key = self._cache_key(query, n)
        cached = self._read_cache(key)
        if cached is not None:
            self.stats.hits += 1
            self._log("arXiv cache hit for '" + query[:50] + "'")
            return cached
        self.stats.misses += 1

        last_error: Exception | None = None
        for attempt in range(self.config.max_attempts):
            self._wait_for_slot()
            self.stats.requests += 1
            try:
                response = self.session.get(
                    ARXIV_API_URL,
                    params={
                        "search_query": to_search_query(query),
                        "start": 0,
                        "max_results": n,
                        "sortBy": "relevance",
                        "sortOrder": "descending",
                    },
                    timeout=self.config.timeout_s,
                    headers={"User-Agent": self.config.user_agent},
                )
                if response.status_code != 200:
                    raise ArxivError(
                        "arXiv returned HTTP "
                        + str(response.status_code)
                        + " for '"
                        + query[:60]
                        + "'"
                    )
                papers = parse_atom(response.text, self.config.abstract_chars)
                self._write_cache(key, papers)
                return papers
            except Exception as exc:  # noqa: BLE001 - re-raised after retries
                last_error = exc
                self.stats.errors += 1
                message = (
                    "arXiv attempt "
                    + str(attempt + 1)
                    + "/"
                    + str(self.config.max_attempts)
                    + " for '"
                    + query[:60]
                    + "' failed: "
                    + str(exc)
                )
                self.stats.error_messages.append(message)
                self._log(message)
                if attempt < self.config.max_attempts - 1:
                    self._sleep(self.config.backoff_base_s * (2**attempt))

        raise ArxivError(
            "arXiv search failed for '"
            + query[:60]
            + "' after "
            + str(self.config.max_attempts)
            + " attempt(s): "
            + str(last_error)
        )
