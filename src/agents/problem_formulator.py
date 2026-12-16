"""ProblemFormulator agent: designs a prediction research question and retrieves literature."""
from __future__ import annotations

import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any

import requests
import yaml

from src import dataset_texts
from src import prompt_layout
from src import registry_resolver
from src.agents.base import BaseAgent, parse_llm_json
from src.spec_contract import (
    reconcile_refined_research_question,
    write_reconciliation_record,
)

# Backward-compatible re-export of HSLS:09 temporal ordering
from src.dataset_adapter import HSLS09_TEMPORAL_ORDER as TEMPORAL_ORDER  # noqa: F401


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------


def _build_registry_var_map(registry: dict) -> dict[str, dict]:
    """Return a flat {variable_name: metadata_dict} map from all registry sections."""
    var_map: dict[str, dict] = {}
    variables = registry.get("variables", {})

    # Outcomes section (flat list)
    for var in variables.get("outcomes", []):
        if isinstance(var, dict) and "name" in var:
            var_map[var["name"]] = var

    # Predictors section (nested dict of lists keyed by category)
    predictors = variables.get("predictors", {})
    if isinstance(predictors, dict):
        for _category, var_list in predictors.items():
            if isinstance(var_list, list):
                for var in var_list:
                    if isinstance(var, dict) and "name" in var:
                        var_map[var["name"]] = var

    return var_map


def _get_tier3_exact_matches(registry: dict) -> set[str]:
    """Return exact-match variable names excluded by Tier 3 rules."""
    tier3 = registry.get("tier3_exclusion_rules", {})
    return set(tier3.get("exact_matches", []))


def _spec_one_liner(spec: dict) -> str:
    """Return a compact one-liner describing a research spec for diversity injection."""
    outcome = spec.get("outcome_variable", "?")
    rq = spec.get("research_question", "")
    n_preds = len(spec.get("predictor_set", []))
    novelty = spec.get("novelty_score_self_assessment", "?")
    summary = rq[:80] if rq else f"outcome={outcome}"
    return f"{summary} | {n_preds} predictors | novelty={novelty}"


# ---------------------------------------------------------------------------
# Citation verification helpers (3-layer system, inspired by AutoResearchClaw)
# ---------------------------------------------------------------------------

_JACCARD_THRESHOLD = 0.80
_CROSSREF_BASE_URL = "https://api.crossref.org/works"
_CROSSREF_TIMEOUT_S = 5


def _tokenize_title(title: str) -> set[str]:
    """Lowercase word tokenization for Jaccard title similarity."""
    return set(re.sub(r"[^\w\s]", "", title.lower()).split())


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


_RANK_MISSING = 10 ** 6


def _int_cfg(cfg: dict, key: str, default: int) -> int:
    """Read an int config value, falling back to ``default`` on anything odd.

    A typo in ``config.yaml`` must never abort literature retrieval — the
    stage runs first and a crash here costs the whole pipeline run.
    """
    try:
        value = cfg.get(key, default)
        return default if value is None else int(value)
    except (TypeError, ValueError):
        return default


def _retrieval_rank_or_last(paper: dict) -> int:
    """S2 relevance rank of a record; last place when absent or unusable.

    Legacy pools (and arXiv records) carry no ``retrieval_rank`` at all, and
    a pool round-tripped through JSON can carry it as a string. Both degrade
    to "least relevant" rather than raising.
    """
    rank = paper.get("retrieval_rank")
    if rank is None:
        return _RANK_MISSING
    try:
        return int(rank)
    except (TypeError, ValueError):
        return _RANK_MISSING


def _best_title_record(
    paper: dict,
    real_title_tokens: list[tuple[set[str], dict]],
) -> dict | None:
    """The authoritative search record whose title matches this paper best.

    Phase 1i E4: a SUSPICIOUS paper (no id match) still has a matching search
    result by title; its record is where venue/DOI live, so the merged
    bibliography entry can be completed instead of marked UNVERIFIED.
    """
    title = str(paper.get("title") or "")
    if not title:
        return None
    tokens = _tokenize_title(title)
    best: tuple[float, dict] | None = None
    for real_tokens, record in real_title_tokens:
        similarity = _jaccard_similarity(tokens, real_tokens)
        if similarity >= _JACCARD_THRESHOLD and (
            best is None or similarity > best[0]
        ):
            best = (similarity, record)
    return best[1] if best is not None else None


def _verify_paper_three_layers(
    paper: dict,
    real_ids: set[str],
    real_title_tokens: list[tuple[set[str], dict]],
) -> str:
    """Return 'VERIFIED', 'SUSPICIOUS', or 'HALLUCINATED' for a single paper.

    Layer 1: exact S2 paper ID match.
    Layer 2: CrossRef title search with Jaccard similarity ≥ 0.80.
    Layer 3: Jaccard against actual S2 result titles ≥ 0.80.
    """
    # Layer 1: exact S2 ID
    if paper.get("paperId") and paper["paperId"] in real_ids:
        return "VERIFIED"

    title = paper.get("title", "")
    if not title:
        return "HALLUCINATED"

    # Layer 2: CrossRef
    try:
        resp = requests.get(
            _CROSSREF_BASE_URL,
            params={"query.title": title, "rows": 1, "select": "title"},
            timeout=_CROSSREF_TIMEOUT_S,
        )
        if resp.status_code == 200:
            items = resp.json().get("message", {}).get("items") or []
            if items:
                cr_title_list = items[0].get("title") or []
                cr_title = cr_title_list[0] if cr_title_list else ""
                if cr_title and _jaccard_similarity(
                    _tokenize_title(title), _tokenize_title(cr_title)
                ) >= _JACCARD_THRESHOLD:
                    return "SUSPICIOUS"
    except Exception:
        pass  # CrossRef unavailable — proceed to Layer 3

    # Layer 3: Jaccard against actual S2 result titles
    paper_tokens = _tokenize_title(title)
    for real_tokens, _ in real_title_tokens:
        if _jaccard_similarity(paper_tokens, real_tokens) >= _JACCARD_THRESHOLD:
            return "SUSPICIOUS"

    return "HALLUCINATED"


class ProblemFormulator(BaseAgent):
    """Designs a prediction research question using HSLS:09 and Semantic Scholar literature."""

    def run(
        self,
        user_prompt: str | None = None,
        revision_instructions: str | None = None,
        findings_memory_summary: str = "",
        n_candidate_specs: int = 1,
        studied_outcomes: list[str] | None = None,
        locked_research_spec: dict | None = None,
        **kwargs: Any,
    ) -> dict:
        """
        Args:
            user_prompt: Optional free-text research direction from the user.
            revision_instructions: Critic feedback from a prior review cycle.
            findings_memory_summary: Summary of prior runs from FindingsMemory.
            n_candidate_specs: Number of candidate specs to generate (1 = current behavior).
            studied_outcomes: Outcome variables already studied in prior runs.
            locked_research_spec: Phase 3b.5 / wiring unblock. When non-None,
                threaded into _build_user_message so the causal_soo PF prompt
                can refine the locked spec rather than complaining there's
                no spec to refine.

        Returns:
            dict with keys ``research_spec`` and ``literature_context``.
        """
        registry = self.load_registry()
        task_template_data = self.load_task_template()

        # Fetch literature BEFORE calling the LLM (S2 + arXiv merged).
        #
        # Audit issue 9(f): a locked research spec is an instruction about
        # what to search for, and it was ignored here -- with --research-spec
        # and no --prompt, the search used the hardcoded prediction/HSLS
        # query list regardless of what the spec said the study was about.
        literature_query = self._literature_query(user_prompt, locked_research_spec)
        s2_context = self._search_literature(literature_query)

        v7_enabled = bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False))
        # In V7, a locked --research-spec already fixes the design; generating
        # N redundant copies of the locked spec multiplies Sonnet spend 3x
        # without exploring distinct RQs. Unlocked runs still branch normally.
        if n_candidate_specs > 1 and not (locked_research_spec is not None and v7_enabled):
            return self._run_multi_branch(
                user_prompt=user_prompt,
                registry=registry,
                task_template_data=task_template_data,
                s2_context=s2_context,
                findings_memory_summary=findings_memory_summary,
                n_candidate_specs=n_candidate_specs,
                studied_outcomes=studied_outcomes or [],
                locked_research_spec=locked_research_spec,
            )

        return self._run_single(
            user_prompt=user_prompt,
            revision_instructions=revision_instructions,
            registry=registry,
            task_template_data=task_template_data,
            s2_context=s2_context,
            findings_memory_summary=findings_memory_summary,
            studied_outcomes=studied_outcomes or [],
            locked_research_spec=locked_research_spec,
        )

    def _run_single(
        self,
        user_prompt: str | None,
        revision_instructions: str | None,
        registry: dict,
        task_template_data: dict,
        s2_context: dict,
        findings_memory_summary: str = "",
        studied_outcomes: list[str] | None = None,
        locked_research_spec: dict | None = None,
    ) -> dict:
        """Single-branch generation — the original behavior."""
        user_message = self._build_user_message(
            registry=registry,
            task_template=task_template_data,
            s2_context=s2_context,
            user_prompt=user_prompt,
            revision_instructions=revision_instructions,
            findings_memory_summary=findings_memory_summary,
            prior_specs=[],
            studied_outcomes=studied_outcomes or [],
            locked_research_spec=locked_research_spec,
        )

        llm_response = self.call_llm(user_message)
        parsed = parse_llm_json(llm_response)

        research_spec = parsed.get("research_spec") or {}
        if locked_research_spec is not None:
            research_spec, reconciliation = reconcile_refined_research_question(
                locked_research_spec, research_spec
            )
            if reconciliation is not None:
                record_path = write_reconciliation_record(
                    self.ctx.output_dir, reconciliation
                )
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Refined research question reverted to the locked spec: "
                        "it promised "
                        + "; ".join(
                            v.get("description", "?")
                            for v in reconciliation["violations"]
                        )
                        + " which the locked spec does not declare"
                        + (f" (record: {record_path})" if record_path else "")
                    ),
                })
        research_spec = self._host_tie_words(research_spec, locked_research_spec, "ProblemFormulator, its spec")
        literature_context = parsed.get("literature_context") or s2_context
        # PHASE1I section 5.4 (I32): keep the retrieval record (paper year,
        # age windows, per-window counts) on the context the run persists, so
        # the round's reference evidence can see what the search covered even
        # though the LLM selects only a few papers to show.
        if isinstance(s2_context.get("retrieval"), dict):
            literature_context.setdefault("retrieval", s2_context["retrieval"])
        literature_context = self._filter_hallucinated_papers(literature_context, s2_context)
        literature_context = self._filter_literature_quality(
            literature_context, research_spec, registry
        )

        self._log_validation_warnings(research_spec, registry)

        return {
            "research_spec": research_spec,
            "literature_context": literature_context,
            # Arc P3: keep the FULL retrieved pool, not just the 8-12 the
            # model echoed. The Writer tops the reference list back up
            # from this to reach venue citation norms; discarding it was
            # the reason manuscripts carried 4-26 references.
            "retrieved_literature": s2_context,
        }

    def _run_multi_branch(
        self,
        user_prompt: str | None,
        registry: dict,
        task_template_data: dict,
        s2_context: dict,
        findings_memory_summary: str,
        n_candidate_specs: int,
        studied_outcomes: list[str],
        locked_research_spec: dict | None = None,
    ) -> dict:
        """N-branch generation: generate N candidate specs and select the best."""
        candidates: list[dict] = []
        literature_contexts: list[dict] = []
        prior_specs: list[str] = []

        for i in range(n_candidate_specs):
            user_message = self._build_user_message(
                registry=registry,
                task_template=task_template_data,
                s2_context=s2_context,
                user_prompt=user_prompt,
                revision_instructions=None,
                findings_memory_summary=findings_memory_summary,
                prior_specs=prior_specs,
                studied_outcomes=studied_outcomes,
                locked_research_spec=locked_research_spec,
            )
            # Increasing temperature for diversity: 0.7 → 0.85 → 1.0
            temp_override = min(0.7 + i * 0.15, 1.0)
            llm_response = self.call_llm(user_message, temperature_override=temp_override)

            try:
                parsed = parse_llm_json(llm_response)
            except (ValueError, json.JSONDecodeError):
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": f"Multi-branch: failed to parse candidate {i + 1}; skipping.",
                })
                continue

            spec = parsed.get("research_spec") or {}
            lit = self._filter_hallucinated_papers(
                parsed.get("literature_context") or s2_context, s2_context
            )
            lit = self._filter_literature_quality(lit, spec, registry)
            candidates.append(spec)
            literature_contexts.append(lit)
            prior_specs.append(_spec_one_liner(spec))

        if not candidates:
            # All branches failed — fall back to single-branch
            return self._run_single(
                user_prompt=user_prompt,
                revision_instructions=None,
                registry=registry,
                task_template_data=task_template_data,
                s2_context=s2_context,
                findings_memory_summary=findings_memory_summary,
                studied_outcomes=studied_outcomes,
            )

        best_idx = self._select_best_candidate(candidates, registry, studied_outcomes, user_prompt)
        best_spec = candidates[best_idx]
        best_lit = literature_contexts[best_idx]
        if locked_research_spec is not None:
            best_spec, reconciliation = reconcile_refined_research_question(
                locked_research_spec, best_spec
            )
            if reconciliation is not None:
                write_reconciliation_record(self.ctx.output_dir, reconciliation)
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Refined research question reverted to the locked spec: "
                        "it promised analyses the locked spec does not declare"
                    ),
                })

        best_spec = self._host_tie_words(best_spec, locked_research_spec, "ProblemFormulator, the best of several branches")
        self._log_validation_warnings(best_spec, registry)
        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": (
                f"Multi-branch: generated {len(candidates)} candidates, "
                f"selected candidate {best_idx + 1} "
                f"(outcome={best_spec.get('outcome_variable', '?')})."
            ),
        })

        return {
            "research_spec": best_spec,
            "literature_context": best_lit,
            # Arc P3: full retrieved pool (see _run_single).
            "retrieved_literature": s2_context,
        }

    def patch_spec(
        self,
        *,
        research_spec: dict,
        red_team_feedback: str,
        registry: dict | None = None,
        s2_context: dict | None = None,
        literature_context: dict | None = None,
        user_prompt: str | None = None,
        findings_memory_summary: str = "",
    ) -> dict:
        """V7 M3.1: Execute ONE targeted patch pass addressing Red-Teamer critiques.

        Keeps valid registry variables, temporal ordering, and verified
        citations intact while repairing specific methodological flaws flagged
        by the Stage 1 Red-Teamer.
        """
        reg = registry if isinstance(registry, dict) else self.load_registry()
        task_template_data = self.load_task_template()
        pool = s2_context if isinstance(s2_context, dict) else (literature_context or {})

        base_message = self._build_user_message(
            registry=reg,
            task_template=task_template_data,
            s2_context=pool,
            user_prompt=user_prompt,
            revision_instructions=None,
            findings_memory_summary=findings_memory_summary,
            prior_specs=[],
            studied_outcomes=[],
            locked_research_spec=None,
        )
        patch_suffix = (
            "## Current Candidate research_spec.json (PATCH THIS SPEC)\n"
            + prompt_layout.json_block(research_spec)
            + "\n\n"
            + red_team_feedback
            + "\n\n## Targeted Patch Task\n"
            "Return the patched `research_spec` and `literature_context` as ONE JSON "
            "object wrapped in a ```json code block. Apply ONLY the minimal edits "
            "needed to resolve the critical/major critiques above. Every variable name "
            "must exist in the Dataset Registry above, satisfy temporal ordering, and "
            "every paper in literature_context.papers must come verbatim from the "
            "retrieved literature."
        )
        try:
            llm_response = self.call_llm(
                patch_suffix,
                cache_prefix=base_message,
            )
        except TypeError as exc:
            if "cache_prefix" in str(exc):
                llm_response = self.call_llm(f"{base_message}\n\n{patch_suffix}")
            else:
                raise

        parsed = parse_llm_json(llm_response)
        patched_spec = parsed.get("research_spec") or {}
        if not isinstance(patched_spec, dict) or not patched_spec:
            patched_spec = dict(research_spec)
        patched_spec = self._host_tie_words(
            patched_spec, None, "ProblemFormulator, Red-Teamer patch"
        )

        raw_lit = parsed.get("literature_context") or literature_context or pool
        if isinstance(pool.get("retrieval"), dict) and isinstance(raw_lit, dict):
            raw_lit.setdefault("retrieval", pool["retrieval"])
        if pool.get("papers"):
            patched_lit = self._filter_hallucinated_papers(raw_lit, pool)
            patched_lit = self._filter_literature_quality(patched_lit, patched_spec, reg)
        else:
            patched_lit = literature_context or raw_lit

        self._log_validation_warnings(patched_spec, reg)
        return {
            "research_spec": patched_spec,
            "literature_context": patched_lit,
            "retrieved_literature": pool,
        }

    def _select_best_candidate(
        self,
        candidates: list[dict],
        registry: dict,
        studied_outcomes: list[str],
        user_prompt: str | None = None,
    ) -> int:
        """Rule-based scoring; returns index of best candidate (no extra LLM call)."""
        # Extract any variable names explicitly mentioned in the user prompt
        explicit_outcomes: set[str] = set()
        if user_prompt:
            explicit_outcomes = set(re.findall(r"\b[A-Z][0-9][A-Z0-9_]+\b", user_prompt))
            if isinstance(registry, dict) and dataset_texts.is_generated(
                registry.get("name")
            ):
                for entry in registry_resolver.variable_entries(registry):
                    vname = entry.get("name")
                    if isinstance(vname, str) and vname.strip():
                        tok = vname.strip()
                        if re.search(
                            r"(?<![A-Za-z0-9_])"
                            + re.escape(tok)
                            + r"(?![A-Za-z0-9_])",
                            user_prompt,
                        ):
                            explicit_outcomes.add(tok)

        scores: list[float] = []
        for spec in candidates:
            score = 0.0
            outcome = spec.get("outcome_variable", "")

            # User explicitly named this outcome → honour their intent over diversity incentive
            if outcome and outcome in explicit_outcomes:
                score += 10.0

            # Prefer unstudied outcomes (only applies when user hasn't specified explicitly)
            elif outcome and outcome not in studied_outcomes:
                score += 2.0

            # Reward higher novelty score
            novelty = spec.get("novelty_score_self_assessment", 3)
            if isinstance(novelty, (int, float)) and novelty > 3:
                score += float(novelty - 3)

            # Penalise temporal violations
            warnings = self.task_template.validate_research_spec(
                spec, registry, self.dataset_adapter
            )
            if any("TEMPORAL VIOLATION" in w for w in warnings):
                score -= 10.0

            scores.append(score)

        return scores.index(max(scores))

    # ------------------------------------------------------------------
    # Semantic Scholar API
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Semantic Scholar helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _literature_query(
        user_prompt: str | None,
        locked_research_spec: dict | None,
    ) -> str | None:
        """What the literature search should be about.

        An explicit prompt wins. Otherwise a locked spec supplies the
        research question, and failing that the outcome: a search for a
        spec's own subject beats a search for whatever the default query
        list happens to say. Returning None keeps the old default-list
        behaviour for a run with neither.
        """
        if user_prompt and user_prompt.strip():
            return user_prompt
        if not isinstance(locked_research_spec, dict):
            return None
        for key in ("research_question", "topic", "title"):
            value = locked_research_spec.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        outcome = locked_research_spec.get("outcome_label")
        if isinstance(outcome, str) and outcome.strip():
            task = locked_research_spec.get("task_type") or ""
            return f"{outcome.strip()} {task} educational data mining".strip()
        return None

    _DEFAULT_S2_QUERIES: list[str] = [
        "educational data mining prediction student achievement high school",
        "machine learning student outcome prediction longitudinal survey",
        "postsecondary access college enrollment academic predictors",
    ]

    def _seed_queries(self) -> list[str]:
        """Dataset-and-topic core searches from the registry (§4)."""
        try:
            registry = self.load_registry() or {}
        except registry_resolver.RunRegistryError:
            # Phase 1j batch 54a, rule 4 after its diff review: a refused run
            # registry is never swallowed here.
            raise
        except Exception:  # noqa: BLE001
            return []
        seeds = registry.get("seed_queries") or []
        return [str(seed) for seed in seeds if str(seed).strip()][:2]

    def _generate_search_queries(self, user_prompt: str | None) -> list[str]:
        """Use a lightweight LLM call to convert a user prompt into 3 short S2 keyword queries.

        Each query must be 4–8 words — the sweet spot for the S2 full-text search endpoint.
        Falls back to ``_DEFAULT_S2_QUERIES`` on any failure.
        """
        if not user_prompt:
            return self._DEFAULT_S2_QUERIES

        try:
            if dataset_texts.is_generated(
                getattr(getattr(self, "ctx", None), "dataset_name", None)
            ):
                rules_block = (
                    "- Each query must be 4–8 words (no more).\n"
                    "- Use general educational/research terms — do NOT include dataset identifiers, "
                    "raw variable codes, or year ranges.\n"
                    "- Queries should cover: (1) the primary outcome or construct, "
                    "(2) the methodology, (3) the broader domain.\n"
                )
            else:
                rules_block = (
                    "- Each query must be 4–8 words (no more).\n"
                    "- Use general educational/ML terms — do NOT include dataset identifiers "
                    "(e.g. 'HSLS:09', 'NCES'), variable names (e.g. 'X4EVRATNDCLG'), "
                    "or year ranges.\n"
                    "- Queries should cover: (1) the prediction outcome, "
                    "(2) the methodology, (3) the broader domain.\n"
                )
            instruction = (
                "You are a research librarian helping search Semantic Scholar.\n"
                "Given the research topic below, produce EXACTLY 3 short keyword search queries "
                "suitable for the Semantic Scholar API.\n\n"
                "Rules:\n"
                + rules_block
                + "- Return ONLY a JSON array of 3 strings, no other text.\n\n"
                f"Research topic: {user_prompt}"
            )
            response = self.call_llm(instruction, max_tokens=512)
            # Strip any markdown fences and parse
            cleaned = re.sub(r"^```(?:json)?\s*", "", response.strip(), flags=re.MULTILINE)
            cleaned = re.sub(r"\s*```\s*$", "", cleaned.strip(), flags=re.MULTILINE)
            queries = json.loads(cleaned)
            if isinstance(queries, list) and len(queries) >= 1:
                valid = [str(q).strip() for q in queries if str(q).strip()][:3]
                if valid:
                    self.ctx.log.append({
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"S2 keyword queries generated: {valid}",
                    })
                    return valid
        except Exception as exc:  # noqa: BLE001
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": f"Query generation failed ({exc}); using defaults.",
            })
        return self._DEFAULT_S2_QUERIES

    # Arc P5 (F-P5-DEPTH-RECENCY-SKEW): the ranking signals are requested
    # here AND hand-mapped in the comprehension below. Adding a name to
    # this string without extending the mapping is a silent no-op.
    # All of these are free on /paper/search: no extra quota, no extra
    # request, only a larger response payload. `tldr` is deliberately
    # excluded (model-generated, sparse, duplicates `abstract`).
    _S2_FIELDS: str = (
        "paperId,title,authors,year,abstract,venue,externalIds,"
        "citationCount,influentialCitationCount,referenceCount,"
        "publicationDate,fieldsOfStudy,publicationTypes,isOpenAccess"
    )

    # Tag stamped on records retrieved by the unwindowed seminal-work
    # query so the trim (and any downstream ranker) can tell them apart
    # from the topical queries' records.
    _SEMINAL_QUERY_TAG: str = "__seminal__"

    def _run_single_s2_query(
        self,
        query: str,
        base_url: str,
        limit: int,
        headers: dict[str, str],
        max_retries: int,
        backoff_base: float,
        backoff_factor: float,
        use_jitter: bool,
        delay_s: float,
        year_range: str | None = None,
        min_citation_count: int | None = None,
    ) -> list[dict]:
        """Execute one S2 search query with retry/backoff. Returns list of paper dicts.

        Args:
            year_range: S2 ``year`` filter value, or ``None`` to send no
                year filter at all. S2 accepts ``"2019"``, ``"2016-2020"``
                (inclusive), ``"2010-"`` (open forward) and ``"-2015"``
                (open backward). ``None`` is what makes seminal work
                reachable — a rolling "last N years" window can never
                return it (F-P5-DEPTH-RECENCY-SKEW).
            min_citation_count: server-side ``minCitationCount`` filter,
                or ``None`` to omit. Used by the seminal-work query to
                force a high-influence slice into the pool independent of
                where relevance ranking happened to place it.
        """
        last_exc: Exception | None = None
        retryable = True

        for attempt in range(max_retries + 1):
            try:
                if attempt == 0:
                    time.sleep(delay_s)
                else:
                    delay = backoff_base * (backoff_factor ** (attempt - 1))
                    if use_jitter:
                        delay *= random.uniform(0.75, 1.25)
                    self.ctx.log.append({
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"S2 retry {attempt}/{max_retries} for '{query[:50]}' after {delay:.1f}s",
                    })
                    time.sleep(delay)

                params: dict[str, Any] = {
                    "query": query,
                    # Arc P3: `venue` is REQUIRED for honest BibTeX.
                    # Without it every non-arXiv entry fell back to a
                    # fabricated EDM-proceedings booktitle.
                    "fields": self._S2_FIELDS,
                    "limit": limit,
                }
                if year_range:
                    params["year"] = year_range
                if min_citation_count:
                    params["minCitationCount"] = min_citation_count

                resp = requests.get(
                    f"{base_url}/paper/search",
                    params=params,
                    headers=headers,
                    timeout=15,
                )

                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    retryable = False
                    if resp.status_code == 403:
                        raise requests.RequestException(
                            "S2 API HTTP 403 — set SEMANTIC_SCHOLAR_API_KEY in environment."
                        )
                    raise requests.RequestException(
                        f"S2 API HTTP {resp.status_code} (non-retryable)"
                    )

                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.RequestException(
                        f"S2 API HTTP {resp.status_code} (retryable)"
                    )

                data = resp.json()
                return [
                    {
                        "paperId": item.get("paperId", ""),
                        "title": item.get("title", ""),
                        "authors": [a.get("name", "") for a in item.get("authors", [])],
                        "year": item.get("year"),
                        "abstract": item.get("abstract") or "",
                        "venue": item.get("venue") or "",
                        "doi": (item.get("externalIds") or {}).get("DOI") or "",
                        # Arc P5 — ranking signals. None (not 0) when S2
                        # omits them, so a ranker can tell "no data" from
                        # "genuinely uncited"; a 0 default would rank every
                        # record S2 has no counts for dead last.
                        "citationCount": item.get("citationCount"),
                        "influentialCitationCount": item.get("influentialCitationCount"),
                        "referenceCount": item.get("referenceCount"),
                        "publicationDate": item.get("publicationDate") or "",
                        "fieldsOfStudy": item.get("fieldsOfStudy") or [],
                        # Consumed by citations.classify_entry() to pick
                        # @article vs @inproceedings from metadata instead
                        # of guessing from the venue string.
                        "publicationTypes": item.get("publicationTypes") or [],
                        "isOpenAccess": item.get("isOpenAccess"),
                        # Provenance: S2 returns RELEVANCE order and we must
                        # not lose it again (F-P5-DEPTH-RECENCY-SKEW).
                        "matched_query": query,
                        "retrieval_rank": rank,
                        "source": "s2",
                    }
                    for rank, item in enumerate(data.get("data", []))
                    if item.get("paperId")
                ]

            except (requests.ConnectionError, requests.Timeout, requests.RequestException) as exc:
                last_exc = exc
                if not retryable or attempt == max_retries:
                    break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                break

        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": f"S2 query '{query[:50]}' failed after all retries: {last_exc}",
        })
        return []

    @staticmethod
    def _build_year_range(
        year_filter: Any,
        year_floor: Any,
        current_year: int,
    ) -> str | None:
        """Return the S2 ``year`` param value for the topical queries.

        ``year_filter`` is the legacy rolling window in years. A rolling
        window is exactly what made foundational work unreachable
        (F-P5-DEPTH-RECENCY-SKEW): with ``year_filter: 10`` the request
        carried ``year=2016-2026``, so no client-side re-ranking could
        ever surface a 1983 paper — the record was excluded by the
        request itself.

        Semantics:
            ``year_filter`` > 0        -> ``"<current-N>-<current>"`` (legacy)
            ``year_filter`` null/0     -> ``"<year_floor>-<current>"``
            ...and ``year_floor`` null -> ``None`` (no year param at all)
        """
        try:
            window = int(year_filter) if year_filter is not None else 0
        except (TypeError, ValueError):
            window = 0
        if window > 0:
            return f"{current_year - window}-{current_year}"
        if year_floor is None:
            return None
        try:
            floor = int(year_floor)
        except (TypeError, ValueError):
            return None
        return f"{floor}-{current_year}"

    @classmethod
    def _trim_pool_preserving_seminal(
        cls,
        papers: list[dict],
        max_results: int,
        reserve: int,
    ) -> list[dict]:
        """Trim to ``max_results`` without discarding the seminal records.

        The pool is trimmed off a year-descending sort, so the records the
        seminal query exists to retrieve — the oldest ones — are the first
        casualties. Retrieving them and then trimming them away would make
        the whole retrieval change a no-op. Up to ``reserve`` seminal
        records displace the *least relevant* non-seminal records (worst
        ``retrieval_rank`` first) rather than the newest ones.
        """
        if max_results <= 0:
            return []
        if len(papers) <= max_results or reserve <= 0:
            return papers[:max_results]

        kept = list(papers[:max_results])
        dropped_seminal = [
            p for p in papers[max_results:]
            if p.get("matched_query") == cls._SEMINAL_QUERY_TAG
        ]
        if not dropped_seminal:
            return kept

        n_kept_seminal = sum(
            1 for p in kept if p.get("matched_query") == cls._SEMINAL_QUERY_TAG
        )
        promote = dropped_seminal[: max(0, reserve - n_kept_seminal)]
        if not promote:
            return kept

        # Eviction order: worst retrieval_rank first, then latest position.
        evictable = [
            (i, p) for i, p in enumerate(kept)
            if p.get("matched_query") != cls._SEMINAL_QUERY_TAG
        ]
        evictable.sort(key=lambda ip: (-_retrieval_rank_or_last(ip[1]), -ip[0]))
        for paper in promote:
            if not evictable:
                break
            idx, _ = evictable.pop(0)
            kept[idx] = paper

        kept.sort(key=lambda p: p.get("year") or 0, reverse=True)
        return kept

    def _run_seminal_s2_query(
        self,
        query: str,
        sem_cfg: dict,
        base_url: str,
        headers: dict[str, str],
        max_retries: int,
        backoff_base: float,
        backoff_factor: float,
        use_jitter: bool,
        delay_s: float,
    ) -> list[dict]:
        """One extra, deliberately UNWINDOWED S2 request for seminal work.

        ``minCitationCount`` is a server-side filter, so this forces a
        high-influence slice into the pool independent of where relevance
        ranking happened to place it. Failure is non-fatal by contract:
        the caller keeps whatever the topical queries returned.

        Cost: +1 request and ~+1.5 s (1.0 s inter-query pause + the
        existing ``request_delay_s``) per run. No added quota.
        """
        try:
            time.sleep(1.0)
            papers = self._run_single_s2_query(
                query=query,
                base_url=base_url,
                limit=int(sem_cfg.get("limit", 20)),
                headers=headers,
                max_retries=max_retries,
                backoff_base=backoff_base,
                backoff_factor=backoff_factor,
                use_jitter=use_jitter,
                delay_s=delay_s,
                year_range=None,  # explicitly unwindowed — the whole point
                min_citation_count=int(sem_cfg.get("min_citations", 50)),
            )
        except Exception as exc:  # noqa: BLE001 — must never abort the search
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": f"S2 seminal query failed (non-fatal): {exc}",
            })
            return []
        for paper in papers:
            paper["matched_query"] = self._SEMINAL_QUERY_TAG
        return papers

    #: PHASE1I section 5.4 (I32 / K16): the age windows the retrieval covers,
    #: relative to the paper's year (0-2, 3-5, 6-10, 11-20 years). The
    #: reference composer's bins are le2/3_5/6_10/11_20; searching each window
    #: separately is what puts candidates in the middle bins at all. The
    #: recorded phase-1h pools were 64-100% from the last two years, so the
    #: 3-5-year share was below the anchors' p10 in 10/14 drafts.
    _AGE_WINDOWS: tuple[tuple[int, int, str], ...] = (
        (0, 2, "0-2"),
        (3, 5, "3-5"),
        (6, 10, "6-10"),
        (11, 20, "11-20"),
    )

    #: Target share of the retrieved pool per age window, from the pooled
    #: pre-2022 anchor reference-age profile the composer uses
    #: (src.literature_relevance.ANCHOR_REFERENCE_AGE_PROFILE, derived from
    #: runs/phase1g_pre2022_anchor_profile.json). Normalised over the four
    #: retrieval windows and used only to decide how many candidates each
    #: window contributes to the trimmed pool.
    _RETRIEVAL_WINDOW_SHARES: dict[str, float] = {
        "0-2": 0.2315 / (0.2315 + 0.2247 + 0.2276 + 0.1877),
        "3-5": 0.2247 / (0.2315 + 0.2247 + 0.2276 + 0.1877),
        "6-10": 0.2276 / (0.2315 + 0.2247 + 0.2276 + 0.1877),
        "11-20": 0.1877 / (0.2315 + 0.2247 + 0.2276 + 0.1877),
    }

    def _paper_year(self) -> int:
        """The year the age windows are measured against.

        PHASE1I section 5.4 defines the windows relative to the paper's year.
        This pipeline writes each manuscript during the run, so the paper year
        is the run year (UTC); a study can pin it with literature.paper_year
        for a replay or a back-dated paper. The resolved value is recorded in
        the retrieval record.
        """
        configured = (self.config.get("literature") or {}).get("paper_year")
        if configured is not None:
            try:
                return int(configured)
            except (TypeError, ValueError):
                pass
        return datetime.utcnow().year

    @classmethod
    def _window_year_range(cls, window: tuple[int, int, str], paper_year: int) -> str:
        """S2 year filter for one age window: inclusive bounds."""
        low, high, _label = window
        return f"{paper_year - high}-{paper_year - low}"

    @staticmethod
    def _age_windows_enabled(cfg: dict) -> bool:
        """Whether per-window retrieval is on (PHASE1I I32; default on).

        semantic_scholar.age_windows: false restores the pre-1i single window
        for a replay of an archived run; it is recorded in the retrieval
        record so a fallback pool is never mistaken for a windowed one.
        """
        value = cfg.get("age_windows", True)
        if isinstance(value, dict):
            return bool(value.get("enabled", True))
        return bool(value)

    @classmethod
    def _trim_pool_allocating_age_windows(
        cls,
        papers: list[dict],
        max_results: int,
        reserve: int,
    ) -> list[dict]:
        """Trim the merged pool while keeping candidates from EVERY age window.

        The pre-1i trim sorted the pool by year and cut it at max_results, so a
        run of recent results pushed every older candidate out of the pool the
        composer sees. Here each age window keeps a quota derived from the
        anchor reference-age profile, the seminal reservation is preserved, and
        any remaining room is filled by the best-ranked leftovers. Ordering
        inside a window is the service's own relevance order (retrieval_rank),
        never the date.
        """
        if max_results <= 0:
            return []
        if len(papers) <= max_results:
            return list(papers)
        seminal = [
            paper
            for paper in papers
            if paper.get("matched_query") == cls._SEMINAL_QUERY_TAG
        ]
        by_window: dict[str, list[dict]] = {}
        for paper in papers:
            if paper.get("matched_query") == cls._SEMINAL_QUERY_TAG:
                continue
            label = str(paper.get("retrieval_window") or "unwindowed")
            by_window.setdefault(label, []).append(paper)
        kept_seminal = seminal[: max(0, reserve)]
        kept: list[dict] = list(kept_seminal)
        slot_pool = max(0, max_results - len(kept))
        if by_window:
            labels = sorted(by_window)
            shares = {
                label: cls._RETRIEVAL_WINDOW_SHARES.get(
                    label, 1.0 / max(1, len(labels))
                )
                for label in labels
            }
            exact = {label: slot_pool * shares[label] for label in labels}
            # Every window keeps at least one slot, and the quotas never
            # exceed the room available (largest-remainder correction).
            quota = {label: min(max(1, int(exact[label])), len(by_window[label])) for label in labels}
            while sum(quota.values()) > slot_pool:
                reducible = [
                    label
                    for label in labels
                    if quota[label] > 1
                ]
                if not reducible:
                    break
                victim = max(reducible, key=lambda label: quota[label] - exact[label])
                quota[victim] -= 1
            order = sorted(
                labels, key=lambda label: -(exact[label] - int(exact[label]))
            )
            for label in order:
                if sum(quota.values()) >= slot_pool:
                    break
                if quota[label] < len(by_window[label]):
                    quota[label] += 1
            for label in labels:
                ordered = sorted(
                    by_window[label],
                    key=lambda paper: (
                        _retrieval_rank_or_last(paper),
                        -(paper.get("year") or 0),
                    ),
                )
                kept.extend(ordered[: quota[label]])
            used = {id(paper) for paper in kept}
            leftovers = [paper for paper in papers if id(paper) not in used]
            room = max_results - len(kept)
            if room > 0:
                leftovers.sort(
                    key=lambda paper: (
                        0
                        if paper.get("matched_query") == cls._SEMINAL_QUERY_TAG
                        else 1,
                        _retrieval_rank_or_last(paper),
                        -(paper.get("year") or 0),
                    )
                )
                kept.extend(leftovers[:room])
        else:
            kept = list(papers[:max_results])
        kept.sort(key=lambda paper: paper.get("year") or 0, reverse=True)
        return kept

    def _search_semantic_scholar(self, user_prompt: str | None) -> dict:
        """Query S2 with multiple short keyword queries and return merged results.

        Inspired by AutoResearchClaw's ``search_papers_multi_query`` pattern:
        run 2–3 focused keyword queries, merge by paperId, deduplicate, and sort
        by year descending.  This avoids the zero-result problem caused by passing
        long natural-language prompts or dataset-specific identifiers to the S2
        full-text search endpoint.

        Arc P5: the topical queries no longer carry a rolling recency floor,
        and one extra unwindowed high-citation query runs after them, so
        foundational work is reachable at all (F-P5-DEPTH-RECENCY-SKEW).
        Cost: 4 S2 requests per run instead of 3, ~+1.5 s, no added quota.
        """
        cfg = self.config.get("semantic_scholar", {})
        base_url = cfg.get("base_url", "https://api.semanticscholar.org/graph/v1")
        max_results = int(cfg.get("max_results", 10))
        delay_s = float(cfg.get("request_delay_s", 0.5))
        max_retries = int(cfg.get("max_retries", 3))
        backoff_base = float(cfg.get("backoff_base_s", 1.0))
        backoff_factor = float(cfg.get("backoff_factor", 2.0))
        use_jitter = bool(cfg.get("backoff_jitter", True))
        sem_cfg = cfg.get("seminal_query") or {}

        current_year = datetime.utcnow().year
        year_range = self._build_year_range(
            cfg.get("year_filter", 10), cfg.get("year_floor", 1900), current_year
        )

        s2_api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        headers: dict[str, str] = {}
        if s2_api_key:
            headers["X-API-KEY"] = s2_api_key

        # Generate short keyword queries from user_prompt via lightweight LLM call
        queries = self._generate_search_queries(user_prompt)
        if (self.config.get("literature") or {}).get("seeded_queries"):
            queries = list(dict.fromkeys(queries + self._seed_queries()))
        per_query_limit = max(max_results, 10)  # fetch at least 10 per query before dedup

        # Run all queries and merge by paperId (dedup).  PHASE1I section 5.4
        # (I32/K16): each age window is searched once with EVERY query, so the
        # composer receives candidates in the 3-5, 6-10 and 11-20-year bins.
        seen_ids: set[str] = set()
        merged_papers: list[dict] = []
        paper_year = self._paper_year()
        windows_enabled = self._age_windows_enabled(cfg)
        retrieval: dict = {
            "paper_year": paper_year,
            "paper_year_source": (
                "config.literature.paper_year"
                if (self.config.get("literature") or {}).get("paper_year") is not None
                else "run year (UTC)"
            ),
            "windows_enabled": windows_enabled,
            "window_definition": "age in years relative to the paper year; "
            "0-2, 3-5, 6-10, 11-20",
            "queries": list(queries),
            "windows": [],
            "n_requests": 0,
        }
        request_count = 0

        def _merge(papers: list[dict], label: str | None = None) -> int:
            added = 0
            for paper in papers:
                pid = paper.get("paperId", "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    if label:
                        paper["retrieval_window"] = label
                    merged_papers.append(paper)
                    added += 1
            return added

        if windows_enabled:
            for low, high, label in self._AGE_WINDOWS:
                window_range = self._window_year_range((low, high, label), paper_year)
                window_returned = 0
                window_new = 0
                for i, query in enumerate(queries):
                    if request_count:
                        # Inter-query delay (AutoResearchClaw's 1.5 s pause).
                        time.sleep(1.0)
                    papers = self._run_single_s2_query(
                        query=query,
                        base_url=base_url,
                        limit=per_query_limit,
                        headers=headers,
                        max_retries=max_retries,
                        backoff_base=backoff_base,
                        backoff_factor=backoff_factor,
                        use_jitter=use_jitter,
                        delay_s=delay_s,
                        year_range=window_range,
                    )
                    request_count += 1
                    window_returned += len(papers)
                    window_new += _merge(papers, label)
                    self.ctx.log.append({
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"S2 age window {label} ({window_range}) query "
                            f"{i+1}/{len(queries)} '{query[:60]}': "
                            f"{len(papers)} results, {len(merged_papers)} unique total"
                        ),
                    })
                retrieval["windows"].append(
                    {
                        "label": label,
                        "age_low": low,
                        "age_high": high,
                        "year_range": window_range,
                        "n_returned": window_returned,
                        "n_new": window_new,
                    }
                )
        else:
            # Replay fallback: one window for every query (pre-1i behaviour).
            for i, query in enumerate(queries):
                if request_count:
                    time.sleep(1.0)
                papers = self._run_single_s2_query(
                    query=query,
                    base_url=base_url,
                    limit=per_query_limit,
                    headers=headers,
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    backoff_factor=backoff_factor,
                    use_jitter=use_jitter,
                    delay_s=delay_s,
                    year_range=year_range,
                )
                request_count += 1
                added = _merge(papers)
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"S2 query {i+1}/{len(queries)} '{query[:60]}': "
                        f"{len(papers)} results, {len(merged_papers)} unique total"
                    ),
                })
        retrieval["n_requests"] = request_count

        # Arc P5 (F-P5-DEPTH-RECENCY-SKEW): one extra UNWINDOWED request so
        # foundational work is reachable at all. Skipped when the topical
        # queries produced a degenerate pool — that means S2 is failing or
        # the queries are unusable, and spending another request would only
        # compound 429 exposure for a pool that cannot be used anyway.
        min_primary_pool = _int_cfg(sem_cfg, "min_primary_pool", 3)
        if (
            bool(sem_cfg.get("enabled", True))
            and queries
            and len(merged_papers) >= min_primary_pool
        ):
            seminal = self._run_seminal_s2_query(
                query=queries[0],
                sem_cfg=sem_cfg,
                base_url=base_url,
                headers=headers,
                max_retries=max_retries,
                backoff_base=backoff_base,
                backoff_factor=backoff_factor,
                use_jitter=use_jitter,
                delay_s=delay_s,
            )
            n_new = 0
            for paper in seminal:
                pid = paper.get("paperId", "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    merged_papers.append(paper)
                    n_new += 1
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"S2 seminal query (no year window, minCitationCount="
                    f"{sem_cfg.get('min_citations', 50)}): {len(seminal)} results, "
                    f"{n_new} new, {len(merged_papers)} unique total"
                ),
            })

        # Trim to max_results while keeping candidates from every age window
        # (and never trimming away the seminal records).
        merged_papers.sort(key=lambda p: p.get("year") or 0, reverse=True)
        reserved = _int_cfg(
            sem_cfg, "reserved_pool_slots", _int_cfg(sem_cfg, "limit", 20)
        )
        if windows_enabled:
            final_papers = self._trim_pool_allocating_age_windows(
                merged_papers, max_results, reserved
            )
        else:
            final_papers = self._trim_pool_preserving_seminal(
                merged_papers, max_results, reserved
            )
        kept_by_window: dict[str, int] = {}
        for paper in final_papers:
            label = str(paper.get("retrieval_window") or "unwindowed")
            kept_by_window[label] = kept_by_window.get(label, 0) + 1
        retrieval["n_pool"] = len(merged_papers)
        retrieval["n_kept"] = len(final_papers)
        retrieval["n_kept_by_window"] = kept_by_window
        retrieval["n_seminal_requests"] = 1 if (sem_cfg.get("enabled", True) and queries) else 0
        retrieval["n_requests"] = request_count + int(retrieval["n_seminal_requests"])

        if not final_papers:
            return {
                "search_query": queries[0],
                "papers": [],
                "retrieval": retrieval,
                "novelty_evidence": (
                    "Semantic Scholar returned no results for any search query. "
                    "Citations will be placeholders."
                ),
            }

        return {
            "search_query": queries[0],  # primary query for reference
            "papers": final_papers,
            "retrieval": retrieval,
            "novelty_evidence": "",
        }

    # ------------------------------------------------------------------
    # arXiv search
    # ------------------------------------------------------------------

    _ARXIV_API_URL = "http://export.arxiv.org/api/query"
    _ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}

    def _search_arxiv(
        self,
        queries: list[str],
        max_results_per_query: int | None = None,
    ) -> list[dict]:
        """Query arXiv through the shared, rate-limited client.

        The client enforces the three-second floor across processes, caches
        responses on disk, and raises ArxivError instead of returning an
        empty list when a request fails. A failure here is recorded on
        ctx.errors (and therefore reaches the release decision) rather than
        being a note in the log nobody reads.

        What this method still owns is the per-query loop and the merge: two
        queries can return the same paper, and the pool wants it once.
        """
        from src.arxiv_client import ArxivClient, ArxivConfig, ArxivError

        cfg = ArxivConfig.from_config(self.config)
        if not cfg.enabled:
            return []
        client = ArxivClient(cfg, log=lambda message: self._log_arxiv(message))

        papers: list[dict] = []
        seen_ids: set[str] = set()
        failures: list[str] = []
        for index, query in enumerate(queries):
            try:
                found = client.search(query, max_results_per_query)
            except ArxivError as exc:
                failures.append(str(exc))
                self.ctx.errors.append(
                    f"arXiv literature search failed: {exc}"
                )
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": f"arXiv query {index + 1}/{len(queries)} "
                               f"'{query[:50]}' FAILED: {exc}",
                })
                continue
            added = 0
            for paper in found:
                paper_id = paper.get("paperId", "")
                if not paper_id or paper_id in seen_ids:
                    continue
                seen_ids.add(paper_id)
                papers.append(paper)
                added += 1
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"arXiv query {index + 1}/{len(queries)} '{query[:50]}': "
                    f"{added} new results, {len(papers)} unique total"
                ),
            })

        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": f"arXiv client stats: {client.stats.to_dict()}",
        })

        if failures:
            # Loud, and loudest when nothing at all came back: an empty
            # literature pool is a fact about the search, not a finding.
            if cfg.fail_on_error or len(failures) == len(queries):
                self.ctx.errors.append(
                    f"arXiv returned no results for {len(failures)} of "
                    f"{len(queries)} queries; the literature pool is "
                    "incomplete. See the arXiv client stats in pipeline.log."
                )
        return papers

    def _log_arxiv(self, message: str) -> None:
        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": message,
        })

    # ------------------------------------------------------------------
    # Combined literature search (S2 + arXiv)
    # ------------------------------------------------------------------

    def _search_literature(self, user_prompt: str | None) -> dict:
        """Search both Semantic Scholar and arXiv, merge, deduplicate by title.

        Returns the same dict format as ``_search_semantic_scholar()``.
        """
        # 1. Run S2 search (primary source)
        s2_context = self._search_semantic_scholar(user_prompt)
        s2_papers = s2_context.get("papers", [])

        # 2. Run arXiv search with same queries
        arxiv_cfg = self.config.get("arxiv", {})
        if not arxiv_cfg.get("enabled", True):
            return s2_context

        queries = self._generate_search_queries(user_prompt)
        if (self.config.get("literature") or {}).get("seeded_queries"):
            queries = list(dict.fromkeys(queries + self._seed_queries()))
        arxiv_per_query = int(arxiv_cfg.get("max_results_per_query", 10))
        arxiv_papers = self._search_arxiv(queries, max_results_per_query=arxiv_per_query)

        if not arxiv_papers:
            return s2_context

        # 3. Deduplicate arXiv papers against S2 results by title Jaccard
        s2_title_tokens = [
            _tokenize_title(p.get("title", ""))
            for p in s2_papers
        ]
        new_papers: list[dict] = []
        for arxiv_paper in arxiv_papers:
            arxiv_tokens = _tokenize_title(arxiv_paper.get("title", ""))
            is_dup = any(
                _jaccard_similarity(arxiv_tokens, s2_t) >= 0.80
                for s2_t in s2_title_tokens
                if s2_t
            )
            if not is_dup:
                new_papers.append(arxiv_paper)

        merged = s2_papers + new_papers
        merged.sort(key=lambda p: p.get("year") or 0, reverse=True)

        # Trim to combined max. Second year-descending trim site: without
        # the seminal reservation the arXiv preprints (all recent) would
        # push the newly-retrieved old S2 records straight back out of the
        # pool, making the retrieval change a no-op (F-P5-DEPTH-RECENCY-SKEW).
        s2_cfg = self.config.get("semantic_scholar", {})
        sem_cfg = s2_cfg.get("seminal_query") or {}
        max_total = int(s2_cfg.get("max_results", 20))
        merged = self._trim_pool_preserving_seminal(
            merged,
            max_total,
            _int_cfg(sem_cfg, "reserved_pool_slots", _int_cfg(sem_cfg, "limit", 20)),
        )

        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": (
                f"Literature search merged: {len(s2_papers)} S2 + "
                f"{len(new_papers)} arXiv (deduped) = {len(merged)} total papers"
            ),
        })

        return {
            **s2_context,
            "papers": merged,
        }

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------

    def _build_user_message(
        self,
        registry: dict,
        task_template: dict,
        s2_context: dict,
        user_prompt: str | None,
        revision_instructions: str | None,
        findings_memory_summary: str = "",
        prior_specs: list[str] | None = None,
        studied_outcomes: list[str] | None = None,
        locked_research_spec: dict | None = None,
    ) -> str:
        # Phase 1h H5: filter the registry to this run own spec when one is
        # locked (the batch always locks one); an open-ended run with no spec
        # keeps the full registry because its variable set is not known yet.
        from src.registry_context import registry_for_prompt

        prompt_spec = (
            locked_research_spec
            or getattr(self.ctx, "locked_research_spec", None)
            or getattr(self.ctx, "research_spec", None)
        )
        registry = registry_for_prompt(registry, prompt_spec)
        # Phase 1j WP-T T1: run-shared and near-shared blocks first, in a
        # fixed order (src/prompt_layout.py); the per-call tail -- the draft
        # (locked spec, earlier candidates), the critic's instructions, then
        # the task brief last -- comes after them. The T0 replay
        # (runs/phase1j_cache_layout.md) shows consecutive multi-branch calls
        # share everything before the prior-candidate list, so that list and
        # the instruction belong in the tail.
        v7_enabled = bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False))
        prompt_s2 = s2_context
        if v7_enabled and isinstance(s2_context, dict) and isinstance(s2_context.get("papers"), list):
            slim_papers = []
            for p in s2_context["papers"][:60]:
                if not isinstance(p, dict):
                    continue
                item: dict[str, Any] = {}
                for k in ("paperId", "title", "year", "venue", "citationCount"):
                    if k in p and p[k] is not None:
                        item[k] = p[k]
                authors = p.get("authors")
                if isinstance(authors, list):
                    item["authors"] = authors[:3]
                elif authors is not None:
                    item["authors"] = authors
                abst = p.get("abstract")
                if isinstance(abst, str) and abst.strip():
                    clean_a = " ".join(abst.split())
                    item["abstract"] = clean_a[:280].rstrip() + "..." if len(clean_a) > 280 else clean_a
                slim_papers.append(item)
            prompt_s2 = {
                k: v for k, v in s2_context.items() if k != "papers"
            }
            prompt_s2["papers"] = slim_papers

        shared = [
            "## Dataset Registry (YAML)\n"
            + prompt_layout.yaml_block(yaml.dump(registry, default_flow_style=False, allow_unicode=True)),
            "## Task Template\n"
            + prompt_layout.yaml_block(yaml.dump(task_template, default_flow_style=False, allow_unicode=True)),
            "## Retrieved Literature (Semantic Scholar + arXiv)\n"
            + prompt_layout.json_block(prompt_s2),
        ]
        # V3.2 Arc D: deterministic design-feasibility report + gap
        # matrix. Computed here (not at call sites) so every PF path —
        # fresh generation, multi-candidate, and locked-spec refine —
        # receives them. Both are pure functions of inputs this method
        # already holds; failures are non-fatal (advisory context, and
        # PF must still run on registries predating design_feasibility).
        try:
            from src.design_selector import format_design_report, select_design

            task_type = getattr(self.ctx, "task_type", None)
            is_gen_pf = dataset_texts.is_generated(
                getattr(self.ctx, "dataset_name", None)
            )
            report = select_design(
                registry,
                question=user_prompt,
                intent=(
                    "targeting"
                    if task_type == "causal_itr"
                    else "causal"
                    if task_type == "causal_soo"
                    else "psychometrics"
                    if (task_type == "psychometrics" and is_gen_pf)
                    else None
                ),
            )
            shared.append(format_design_report(report))
        except Exception:
            pass
        try:
            from src.gap_miner import build_gap_matrix, format_gap_matrix

            shared.append(format_gap_matrix(build_gap_matrix(s2_context)))
        except Exception:
            pass
        if findings_memory_summary:
            shared += [
                "## Findings Memory Summary\n" + findings_memory_summary,
            ]
        if studied_outcomes:
            shared += [
                "## Studied Outcomes (already investigated in prior runs)\n"
                + "\n".join(f"  - {o}" for o in studied_outcomes),
            ]
        if user_prompt:
            shared += [
                "## User Research Prompt\n" + user_prompt,
            ]
        # T1 tail, in this order: the draft so far, the critique, the brief.
        tail: list[str] = []
        # Phase 3b.5 (narrow exception #3): wire the locked research_spec
        # through to the user message so the causal_soo PF prompt's
        # "refine the locked spec" branch has the spec to refine.
        if locked_research_spec is not None:
            tail += [
                "## Locked Research Spec (refine, do not redesign)\n"
                + prompt_layout.json_block(locked_research_spec),
            ]
        if prior_specs:
            tail += [
                "## Prior Candidate Specs (already generated this session — generate something DIFFERENT)\n"
                + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(prior_specs)),
            ]
        if revision_instructions:
            tail += [
                "## Revision Instructions from Critic\n" + revision_instructions,
            ]
        if locked_research_spec is not None:
            if dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None)):
                skills_clause = "(G1 DAG, G2 estimand definition)"
            else:
                skills_clause = (
                    "(G1 DAG, G2 estimand definition, hsls09-causal-conventions)"
                )
            task = (
                "Refine the locked research_spec above per the system "
                f"prompt's instructions. Apply the methodology skills {skills_clause} "
                "to the locked treatment, outcome, adjustment set, and "
                "method battery. Flag methodological concerns inline "
                "(ESC-07 median-split, IDF-02 post-treatment covariates, "
                "etc.). DO NOT redesign the study; the user has chosen "
                "the variables and methods deliberately. Select 8-12 of "
                "the most relevant papers from the retrieved literature "
                "to populate literature_context.papers (copy paperId, "
                "title, authors, year, abstract exactly). Return ONLY a "
                "JSON object with 'research_spec' and 'literature_context' "
                "keys, wrapped in a ```json code block."
            )
        else:
            if dataset_texts.is_generated(
                getattr(getattr(self, "ctx", None), "dataset_name", None)
            ):
                texts = dataset_texts.texts_for_run(self.ctx)
                dataset_label = texts.quoted_name() or "the dataset"
                question_kind = {
                    "prediction": "a prediction research question",
                    "causal_soo": "a causal (selection-on-observables) research question",
                    "causal_itr": "a causal individualized-treatment-rule research question",
                    "psychometrics": "a psychometric measurement research question",
                }.get(
                    str(getattr(self.ctx, "task_type", "") or ""),
                    "a research question",
                )
                lead = f"Design {question_kind} using {dataset_label}. "
            else:
                lead = "Design a prediction research question using the HSLS:09 dataset. "
            task = (
                lead
                + "Select 8-12 of the most relevant papers from the retrieved literature "
                "(copy their paperId, title, authors, year, abstract exactly) to populate "
                "literature_context.papers. Ground the novelty claim using these papers. "
                "Return ONLY a JSON object with 'research_spec' and 'literature_context' "
                "keys, wrapped in a ```json code block."
            )
        return prompt_layout.compose_blocks(shared, tail, "## Task\n" + task)

    def _filter_hallucinated_papers(self, literature_context: dict, s2_context: dict) -> dict:
        """Three-layer citation verification (inspired by AutoResearchClaw).

        Layer 1: exact paper ID match (S2 or arXiv IDs from combined search).
        Layer 2: CrossRef title search with Jaccard similarity ≥ 0.80.
        Layer 3: Jaccard against actual search result titles ≥ 0.80.

        Returns ``literature_context`` with papers annotated with a
        ``verification_status`` field (``"VERIFIED"`` or ``"SUSPICIOUS"``);
        ``"HALLUCINATED"`` papers are silently dropped.  The return dict keys are
        identical to the original, so downstream agents are unaffected.
        """
        real_papers = s2_context.get("papers", [])
        real_ids = {p["paperId"] for p in real_papers if p.get("paperId")}
        real_by_id = {
            str(p.get("paperId")): p
            for p in real_papers
            if p.get("paperId")
        }

        if not real_ids:
            # S2 returned nothing — discard any LLM-fabricated papers entirely
            return {
                "search_query": literature_context.get("search_query", s2_context.get("search_query", "")),
                "papers": [],
                "novelty_evidence": literature_context.get("novelty_evidence", s2_context.get("novelty_evidence", "")),
            }

        # Precompute token sets for Layer 3 (avoid re-tokenizing on every paper)
        real_title_tokens: list[tuple[set[str], dict]] = [
            (_tokenize_title(p.get("title", "")), p)
            for p in real_papers
            if p.get("title")
        ]

        verified: list[dict] = []
        suspicious: list[dict] = []

        for paper in literature_context.get("papers", []):
            status = _verify_paper_three_layers(paper, real_ids, real_title_tokens)
            if status == "VERIFIED":
                # Phase 1i round-1 E4 fix: the PF's own JSON carries the
                # LLM-selected fields only (paperId,title,authors,year,abstract)
                # and used to replace the authoritative search record. That
                # dropped venue/DOI, so the bibliography builder marked every
                # retrieved work UNVERIFIED and the completeness gate stripped
                # the recent citations, leaving a seed-only, old bibliography
                # (round-1 medians 13-16.5y, 0/10 in band). Merge the real
                # record over the LLM copy: the search result is the source of
                # bibliographic metadata.
                authoritative = real_by_id.get(str(paper.get("paperId")))
                merged = {**paper, **authoritative} if authoritative else dict(paper)
                verified.append({**merged, "verification_status": "VERIFIED"})
            elif status == "SUSPICIOUS":
                merged = dict(paper)
                authoritative = _best_title_record(
                    paper, real_title_tokens
                )
                if authoritative:
                    merged = {**merged, **authoritative}
                suspicious.append({**merged, "verification_status": "SUSPICIOUS"})
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"Citation '{paper.get('title', '?')[:60]}' not in S2 exact results "
                        "but title matches via CrossRef/Jaccard — marked SUSPICIOUS"
                    ),
                })
            # HALLUCINATED: silently dropped (same as before)

        all_papers = verified + suspicious
        return {**literature_context, "papers": all_papers}

    def _filter_literature_quality(
        self, literature_context: dict, spec: dict, registry: dict
    ) -> dict:
        """§4: relevance threshold and source-quality flags, applied once."""
        from src.literature_quality import filter_and_annotate, write_report

        papers = literature_context.get("papers") or []
        seeds = [
            str(seed)
            for seed in (registry.get("seed_literature") or [])
            if seed
        ]
        kept, report = filter_and_annotate(
            papers,
            spec,
            seeds=seeds,
            config=self.config,
            output_dir=self.ctx.output_dir,
            run_guard=getattr(self.ctx, "run_guard", None),
            stage=str(getattr(self.ctx, "current_state", "") or ""),
        )
        write_report(self.ctx.output_dir, report)
        setattr(self.ctx, "literature_filter", report)
        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"Literature filter: kept {report['n_kept']}/"
                    f"{report['n_in']} at relevance >= {report['threshold']}; "
                    f"{report['n_low_visibility']} low-visibility venue(s)"
                ),
            }
        )
        return {**literature_context, "papers": kept, "filter_report": report}

    def _host_tie_words(self, spec, locked_research_spec, where):
        """Phase 1j batch 33: the host's words for a declared median split.

        In ``research_question``, ``treatment_contrast`` and every string
        under ``treatment`` (src/tie_words.py). Each application that finds
        something adds an entry, saying ``where`` it ran and in which
        revision cycle, to tie_word_reconciliation.json, which keeps the
        ProblemFormulator's text.
        """
        from src.tie_words import reconcile_tie_words, write_record

        try:
            repaired, record = reconcile_tie_words(locked_research_spec, spec)
        except Exception as exc:  # noqa: BLE001 - a failed repair leaves the spec as written
            self.ctx.errors.append("Tie-word repair skipped: " + str(exc))
            return spec
        if record is None:
            return repaired
        where = f"{where}, revision cycle {int(getattr(self.ctx, 'revision_cycle', 0) or 0)}"
        try:
            path = write_record(self.ctx.output_dir, record, where)
        except (OSError, ValueError) as exc:  # a record that cannot be written is not fatal
            path = None
            self.ctx.errors.append("Tie-word record not written: " + str(exc))
        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": (
                "Median split worded in the host's terms in "
                + (", ".join(change["field"] for change in record["changes"]) or "no field")
                + "; other fields with a contrary wording, not changed: "
                + str(len(record["contrary_elsewhere_not_changed"]))
                + "; still found by the broad detector where the list repairs: "
                + str(len(record["broad_detector_after_repair"]))
                + f" ({where}"
                + (f"; record: {path})" if path else ")")
            ),
        })
        return repaired

    def _log_validation_warnings(self, research_spec: dict, registry: dict) -> None:
        warnings = self._validate_spec(research_spec, registry)
        for w in warnings:
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": f"Validation warning: {w}",
                }
            )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_spec(
        self,
        research_spec: dict,
        registry: dict,
    ) -> list[str]:
        """
        Validate the research_spec and return a list of warning strings.

        Delegates to the task template for task-specific validation logic.
        Warnings are non-fatal; the Critic enforces hard failures.
        """
        return self.task_template.validate_research_spec(
            research_spec, registry, self.dataset_adapter
        )
