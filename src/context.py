from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class PipelineState(str, Enum):
    INITIALIZED = "INITIALIZED"
    FORMULATING = "FORMULATING"
    ENGINEERING = "ENGINEERING"
    ANALYZING = "ANALYZING"
    CRITIQUING = "CRITIQUING"
    REVISING = "REVISING"
    WRITING = "WRITING"
    REVIEWING = "REVIEWING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    #: Finished, artifacts written, and NOT fit to release: at least one
    #: deterministic check the run itself ran came back critical.
    #:
    #: Before this existed, a run whose gate said ``passed: false`` and a
    #: run whose gate said ``passed: true`` were byte-identical in
    #: ``current_state`` -- both COMPLETED -- and the process exited 0
    #: either way, so no wrapper could tell them apart. 23 archived runs
    #: carry a failing gate result under ``current_state: "COMPLETED"``,
    #: 11 of them with the paper.pdf still sitting beside it and nothing
    #: on or near that PDF saying it failed.
    INCOMPLETE = "INCOMPLETE"
    ABORTED = "ABORTED"


@dataclass
class PipelineContext:
    # Configuration
    dataset_name: str
    raw_data_path: str
    output_dir: str
    task_type: str = "prediction"
    max_revision_cycles: int = 2

    # Locked research spec from --research-spec CLI flag (Phase 3b.4 / B6).
    # When non-None, ProblemFormulator runs in "refine" mode against this
    # spec rather than generating a new one from scratch. The "refine"
    # branch in the PF prompt is task-type-keyed (introduced in 3b.4
    # sub-wave 2 for task_type='causal_soo').
    locked_research_spec: Optional[dict] = None
    #: Phase 1h section 7: the file the locked spec was loaded from, so every
    #: run_status.json can record provenance.spec_sha256 (the file hash).
    locked_research_spec_path: Optional[str] = None

    # Agent outputs
    research_spec: Optional[dict] = None
    literature_context: Optional[dict] = None
    # Arc P3: full retrieved literature pool (~100 papers) that the
    # Writer tops the reference list up from. literature_context holds
    # only the 8-12 papers the ProblemFormulator selected.
    retrieved_literature: Optional[dict] = None
    data_report: Optional[dict] = None
    results_object: Optional[dict] = None
    review_report: Optional[dict] = None
    paper_text: Optional[str] = None
    paper_outline: Optional[dict] = None
    review_gate_result: Optional[dict] = None

    # Phase 1b: observations the release decision fails closed on.
    latex_repair: Optional[dict] = None
    #: The Writer-stage compile's own record (src.latex_repair.writer_stage_record):
    #: finalize replaces latex_repair, this one stays.
    writer_stage_latex: Optional[dict] = None
    pdf_integrity: Optional[dict] = None
    environment_missing: Optional[str] = None
    primary_analysis_failed: bool = False
    #: Phase 1f section 2.2: why the run ended, when it ended somewhere that
    #: does not write a release record of its own (an early exit before
    #: VERIFYING, an abort, or a crash). The terminal-status writer puts this
    #: string in run_status.json, so every terminal state leaves a reason.
    terminal_reason: Optional[str] = None
    #: The trial of 2026-11-18: every error a host check between the data
    #: stage and the analysis caught and did not turn into a stop, as
    #: {"where", "error"} (Orchestrator._note_swallowed_error). Every writer of
    #: the status file carries the list; the checkpoint keeps it and
    #: Orchestrator._load_checkpoint restores it, so a resumed run's status
    #: holds the entries from before the resume too.
    swallowed_host_errors: list = field(default_factory=list)
    #: Phase 1f section 4.1: the ONE classified display retry after ANALYZING,
    #: and whether it was already spent. Recorded in run_status.json.
    display_retry: Optional[dict] = None
    display_retry_issued: bool = False
    #: §2.1.5: sentences that kept an unknown key after two rewrites and
    #: were deleted, and any unknown key in a primary claim / abstract.
    unknown_key_rewrites: int = 0
    deleted_sentences: list = field(default_factory=list)
    unknown_primary_claims: list = field(default_factory=list)

    #: Phase 1d §1: one record per provider-reported truncation, in call
    #: order. A record says whether the partial response was USED (returned
    #: to a caller that consumed it) or REPLACED by a later successful
    #: response from the same agent. Only a used-and-not-replaced record is
    #: release evidence; a truncation that a retry replaced is logged and
    #: does not block. Serialized so a checkpoint keeps the distinction.
    truncation_records: list = field(default_factory=list)

    # Pipeline metadata
    current_state: str = PipelineState.INITIALIZED
    completed_stages: list = field(default_factory=list)
    revision_cycle: int = 0
    errors: list = field(default_factory=list)
    log: list = field(default_factory=list)
    run_start_time: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    #: Phase 1j batch 54a: the run's own registry, when it was given one
    #: (src.main --run-registry): {"path": "registry.yaml", "sha256": ...,
    #: "source": ...}. None for a run without one. The checkpoint carries it
    #: only when it exists, and Orchestrator._load_checkpoint restores it. The
    #: active registry itself is set only by src.main and the replay bench
    #: (src.registry_resolver.activated), never from here.
    run_registry: Optional[dict] = None

    def to_dict(self) -> dict:
        record = {
            "schema_version": "1.0",
            "timestamp": datetime.utcnow().isoformat(),
            "dataset_name": self.dataset_name,
            "raw_data_path": self.raw_data_path,
            "output_dir": self.output_dir,
            "task_type": self.task_type,
            "max_revision_cycles": self.max_revision_cycles,
            "current_state": self.current_state.value if isinstance(self.current_state, PipelineState) else str(self.current_state),
            "completed_stages": self.completed_stages,
            "revision_cycle": self.revision_cycle,
            "locked_research_spec": self.locked_research_spec,
            "locked_research_spec_path": self.locked_research_spec_path,
            "research_spec": self.research_spec,
            "literature_context": self.literature_context,
            "retrieved_literature": self.retrieved_literature,
            "data_report": self.data_report,
            "results_object": self.results_object,
            "review_report": self.review_report,
            "paper_text": self.paper_text,
            "paper_outline": self.paper_outline,
            "review_gate_result": self.review_gate_result,
            "latex_repair": self.latex_repair,
            "writer_stage_latex": self.writer_stage_latex,
            "pdf_integrity": self.pdf_integrity,
            "environment_missing": self.environment_missing,
            "unknown_key_rewrites": self.unknown_key_rewrites,
            "deleted_sentences": self.deleted_sentences,
            "unknown_primary_claims": self.unknown_primary_claims,
            "truncation_records": self.truncation_records,
            "swallowed_host_errors": self.swallowed_host_errors,
            "primary_analysis_failed": self.primary_analysis_failed,
            "errors": self.errors,
            "log": self.log,
            "run_start_time": self.run_start_time,
        }
        # Batch 54a: written only when the run holds a registry of its own, so
        # a run without one writes the same keys, in the same order, as before.
        if self.run_registry:
            record["run_registry"] = self.run_registry
        return record

    @classmethod
    def from_dict(cls, data: dict) -> PipelineContext:
        ctx = cls(
            dataset_name=data["dataset_name"],
            raw_data_path=data["raw_data_path"],
            output_dir=data["output_dir"],
            task_type=data.get("task_type", "prediction"),
            max_revision_cycles=data.get("max_revision_cycles", 2),
        )
        ctx.current_state = PipelineState(data.get("current_state", "INITIALIZED"))
        ctx.completed_stages = data.get("completed_stages", [])
        ctx.revision_cycle = data.get("revision_cycle", 0)
        ctx.locked_research_spec = data.get("locked_research_spec")
        ctx.locked_research_spec_path = data.get("locked_research_spec_path")
        ctx.research_spec = data.get("research_spec")
        ctx.literature_context = data.get("literature_context")
        ctx.retrieved_literature = data.get("retrieved_literature")
        ctx.data_report = data.get("data_report")
        ctx.results_object = data.get("results_object")
        ctx.review_report = data.get("review_report")
        ctx.paper_text = data.get("paper_text")
        ctx.paper_outline = data.get("paper_outline")
        ctx.review_gate_result = data.get("review_gate_result")
        ctx.latex_repair = data.get("latex_repair")
        ctx.writer_stage_latex = data.get("writer_stage_latex")
        ctx.pdf_integrity = data.get("pdf_integrity")
        ctx.unknown_key_rewrites = int(data.get("unknown_key_rewrites", 0) or 0)
        ctx.deleted_sentences = data.get("deleted_sentences", [])
        ctx.unknown_primary_claims = data.get("unknown_primary_claims", [])
        # Phase 1d §1: default-safe for checkpoints written before this
        # field existed -- an absent record list is empty, and the release
        # code treats "no records but truncation errors on file" as the old
        # fail-closed behaviour rather than as a clean run.
        ctx.truncation_records = data.get("truncation_records", []) or []
        ctx.swallowed_host_errors = data.get("swallowed_host_errors", []) or []
        ctx.environment_missing = data.get("environment_missing")
        ctx.primary_analysis_failed = bool(data.get("primary_analysis_failed", False))
        ctx.errors = data.get("errors", [])
        ctx.log = data.get("log", [])
        ctx.run_start_time = data.get("run_start_time", "")
        ctx.run_registry = data.get("run_registry")
        return ctx
