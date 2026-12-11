"""The shared arXiv client (audit issue 9).

Three properties are worth pinning, because each of them was broken in the
inline client this replaces:

* the three-second floor is enforced ACROSS PROCESSES, not per loop;
* responses are cached, so a re-run does not re-ask;
* a failure is raised, never returned as an empty list that looks like
  "no papers exist on this topic".

The XML parser is a pure function, so the timezone/version/dedup behaviour is
tested without a network at all.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from src.arxiv_client import (
    MIN_INTERVAL_S,
    ArxivClient,
    ArxivConfig,
    ArxivError,
    _FileLock,
    parse_atom,
    strip_version,
    to_search_query,
)

ATOM_ONE = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v3</id>
    <title>Predicting Achievement
      with Trees</title>
    <summary>  A long abstract.  </summary>
    <published>2024-01-02T00:00:00Z</published>
    <author><name>Jane Smith</name></author>
    <author><name>John Doe</name></author>
  </entry>
</feed>"""

ATOM_TWO = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <title>Same paper, older version</title>
    <summary>x</summary>
    <published>2024-01-01T00:00:00Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2402.99999v1</id>
    <title>Another paper</title>
    <summary>y</summary>
    <published>2024-02-01T00:00:00Z</published>
  </entry>
</feed>"""


class _Response:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code


class _FakeSession:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        item = self.responses.pop(0) if self.responses else _Response(ATOM_ONE)
        if isinstance(item, Exception):
            raise item
        return item


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _client(tmp_path: Path, session: Any, clock: _Clock | None = None) -> ArxivClient:
    clock = clock or _Clock()
    cfg = ArxivConfig(cache_dir=str(tmp_path), max_results_per_query=2)
    return ArxivClient(cfg, session=session, clock=clock.time, sleep=clock.sleep)


def _config(cache_dir: Path, **kwargs: Any) -> ArxivConfig:
    base = dict(cache_dir=str(cache_dir), max_results_per_query=2, max_attempts=1)
    base.update(kwargs)
    return ArxivConfig(**base)  # type: ignore[arg-type]


class TestConfig:
    def test_the_three_second_floor_cannot_be_configured_away(self) -> None:
        cfg = ArxivConfig.from_config({"arxiv": {"min_interval_s": 0.1}})
        assert cfg.min_interval_s == MIN_INTERVAL_S == 3.0

    def test_a_larger_interval_is_honoured(self) -> None:
        cfg = ArxivConfig.from_config({"arxiv": {"min_interval_s": 10}})
        assert cfg.min_interval_s == 10.0

    def test_cache_dir_can_be_overridden_by_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("EDM_ARS_CACHE_DIR", str(tmp_path / "cache"))
        assert ArxivConfig.from_config({"arxiv": {}}).cache_dir == str(tmp_path / "cache")

    def test_the_environment_wins_over_the_config_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Deliberate precedence: the env var is the escape hatch.

        A cache shared through config.yaml is right for a real run and wrong
        for a test suite -- one test's cached response becomes the next
        test's fixture, and the rate-limit stamp turns every test into a
        three-second test. The test harness sets the env var; production
        does not.
        """
        monkeypatch.setenv("EDM_ARS_CACHE_DIR", str(tmp_path / "env"))
        cfg = ArxivConfig.from_config({"arxiv": {"cache_dir": str(tmp_path / "cfg")}})
        assert cfg.cache_dir == str(tmp_path / "env")


class TestParsing:
    def test_version_suffix_is_stripped(self) -> None:
        assert strip_version("2401.12345v3") == "2401.12345"
        assert strip_version("2401.12345") == "2401.12345"
        assert strip_version("") == ""

    def test_paper_id_is_unversioned(self) -> None:
        papers = parse_atom(ATOM_ONE)
        assert papers[0]["paperId"] == "arxiv:2401.12345"
        assert papers[0]["url"] == "https://arxiv.org/abs/2401.12345"

    def test_versions_of_one_paper_collapse_to_one_id(self) -> None:
        ids = [p["paperId"] for p in parse_atom(ATOM_TWO)]
        assert ids == ["arxiv:2401.12345", "arxiv:2402.99999"]

    def test_whitespace_in_title_and_summary_is_normalised(self) -> None:
        paper = parse_atom(ATOM_ONE)[0]
        assert paper["title"] == "Predicting Achievement with Trees"
        assert paper["abstract"] == "A long abstract."

    def test_abstract_length_is_configurable(self) -> None:
        long_abstract = "x" * 5000
        xml = (
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            "<id>http://arxiv.org/abs/2401.00001v1</id>"
            "<title>T</title>"
            f"<summary>{long_abstract}</summary>"
            "<published>2024-01-01T00:00:00Z</published>"
            "</entry></feed>"
        )
        assert len(parse_atom(xml, abstract_chars=1200)[0]["abstract"]) == 1200
        assert len(parse_atom(xml, abstract_chars=300)[0]["abstract"]) == 300

    def test_field_prefix_applies_to_every_term(self) -> None:
        assert to_search_query("educational data mining") == (
            "all:educational all:data all:mining"
        )

    def test_empty_query_has_no_terms(self) -> None:
        assert to_search_query("") == ""


class TestRateLimit:
    def test_requests_are_spaced_by_the_floor(self, tmp_path: Path) -> None:
        clock = _Clock()
        session = _FakeSession([_Response(ATOM_ONE), _Response(ATOM_TWO)])
        client = _client(tmp_path, session, clock)

        client.search("first query")
        client.search("second query")

        assert clock.sleeps, "the second request should have waited"
        assert sum(clock.sleeps) >= MIN_INTERVAL_S - 1e-9
        assert session.calls[0]["params"]["search_query"] == to_search_query("first query")

    def test_a_cache_hit_makes_no_request(self, tmp_path: Path) -> None:
        clock = _Clock()
        session = _FakeSession([_Response(ATOM_ONE)])
        client = _client(tmp_path, session, clock)

        first = client.search("same query")
        second = client.search("same query")

        assert first == second
        assert len(session.calls) == 1
        assert client.stats.hits == 1

    def test_the_cache_is_shared_between_instances(self, tmp_path: Path) -> None:
        session_a = _FakeSession([_Response(ATOM_ONE)])
        _client(tmp_path, session_a).search("shared query")

        session_b = _FakeSession([_Response(ATOM_TWO)])
        client_b = _client(tmp_path, session_b)
        papers = client_b.search("shared query")

        assert session_b.calls == [], "second instance should have used the cache"
        assert papers[0]["paperId"] == "arxiv:2401.12345"

    def test_an_expired_cache_entry_is_refetched(self, tmp_path: Path) -> None:
        clock = _Clock()
        session = _FakeSession([_Response(ATOM_ONE), _Response(ATOM_TWO)])
        client = _client(tmp_path, session, clock)
        client.search("expiring query")
        clock.now += client.config.cache_ttl_s + 1
        client.search("expiring query")
        assert len(session.calls) == 2

    def test_the_lock_file_is_removed_after_use(self, tmp_path: Path) -> None:
        path = str(tmp_path / "x.lock")
        with _FileLock(path):
            assert os.path.exists(path)
        assert not os.path.exists(path)

    def test_a_stale_lock_is_broken(self, tmp_path: Path) -> None:
        path = tmp_path / "stale.lock"
        path.write_text("999999")
        os.utime(path, (time.time() - 3600, time.time() - 3600))
        with _FileLock(str(path), stale_after_s=1.0):
            pass
        assert not path.exists()


class TestLoudFailure:
    def test_http_error_raises_after_retries(self, tmp_path: Path) -> None:
        session = _FakeSession([_Response("", 500)])
        client = ArxivClient(
            _config(tmp_path, max_attempts=1),
            session=session,
            clock=_Clock().time,
            sleep=_Clock().sleep,
        )
        with pytest.raises(ArxivError, match="HTTP 500"):
            client.search("query")

    def test_it_never_returns_an_empty_list_to_mean_failure(self, tmp_path: Path) -> None:
        session = _FakeSession([Exception("connection refused")])
        client = ArxivClient(
            _config(tmp_path, max_attempts=1),
            session=session,
            clock=_Clock().time,
            sleep=_Clock().sleep,
        )
        with pytest.raises(ArxivError, match="connection refused"):
            client.search("query")

    def test_a_genuinely_empty_result_is_not_an_error(self, tmp_path: Path) -> None:
        empty = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        session = _FakeSession([_Response(empty)])
        client = _client(tmp_path, session)
        assert client.search("no results query") == []

    def test_retries_then_succeeds(self, tmp_path: Path) -> None:
        session = _FakeSession([_Response("", 503), _Response(ATOM_ONE)])
        client = ArxivClient(
            _config(tmp_path, max_attempts=2, backoff_base_s=0.0),
            session=session,
            clock=_Clock().time,
            sleep=_Clock().sleep,
        )
        papers = client.search("flaky query")
        assert papers[0]["paperId"] == "arxiv:2401.12345"
        assert client.stats.errors == 1

    def test_the_error_is_recorded_for_the_caller(self, tmp_path: Path) -> None:
        session = _FakeSession([_Response("", 500)])
        client = ArxivClient(
            _config(tmp_path, max_attempts=1),
            session=session,
            clock=_Clock().time,
            sleep=_Clock().sleep,
        )
        with pytest.raises(ArxivError):
            client.search("query")
        assert client.stats.error_messages
        assert client.stats.requests == 1


class TestCorruptCache:
    def test_a_corrupt_cache_file_is_ignored(self, tmp_path: Path) -> None:
        session = _FakeSession([_Response(ATOM_ONE)])
        client = _client(tmp_path, session)
        key = client._cache_key("some query", client.config.max_results_per_query)
        Path(client._cache_path(key)).write_text("{not json")
        papers = client.search("some query")
        assert papers
        assert len(session.calls) == 1

    def test_a_missing_papers_field_is_ignored(self, tmp_path: Path) -> None:
        session = _FakeSession([_Response(ATOM_ONE)])
        client = _client(tmp_path, session)
        key = client._cache_key("other query", client.config.max_results_per_query)
        Path(client._cache_path(key)).write_text(json.dumps({"stored_at": 1_000_000.0}))
        assert client.search("other query")
