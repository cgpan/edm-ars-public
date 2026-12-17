"""Typed Research DAG Engine (`qmars/kernel/dag.py`) unifying methodological & empirical execution."""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qmars.kernel.contracts import (
    DAGRunReport,
    NodeExecutionRecord,
    StudyTrack,
    sha256_file,
    utc_now_iso,
)

NodeHandler = Callable[[Path, dict[str, Any]], Mapping[str, Any]]
NodeEventCallback = Callable[[NodeExecutionRecord], None]


@dataclass(frozen=True)
class DAGNode:
    """Declarative specification of one stage in a QMARS research pipeline."""

    node_id: str
    track: StudyTrack
    handler: NodeHandler
    depends_on: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    expected_outputs: tuple[str, ...] = ()
    description: str = ""


@dataclass
class ResearchDAG:
    """Cycle-checked, hash-checkpointed DAG executor with `--resume` and provenance hooks."""

    dag_id: str
    track: StudyTrack
    nodes: list[DAGNode] = field(default_factory=list)

    def add_node(self, node: DAGNode) -> None:
        if any(n.node_id == node.node_id for n in self.nodes):
            raise ValueError(f"Duplicate DAG node_id: {node.node_id!r}")
        self.nodes.append(node)

    def node_map(self) -> dict[str, DAGNode]:
        return {n.node_id: n for n in self.nodes}

    def topological_order(self) -> list[str]:
        """Compute deterministic topological execution order, raising ValueError on cycles or missing deps."""
        by_id = self.node_map()
        for n in self.nodes:
            for dep in n.depends_on:
                if dep not in by_id:
                    raise ValueError(f"Node {n.node_id!r} depends on unknown node {dep!r}")

        state: dict[str, int] = {n.node_id: 0 for n in self.nodes}  # 0=unvisited, 1=visiting, 2=done
        order: list[str] = []

        def _visit(nid: str) -> None:
            if state[nid] == 1:
                raise ValueError(f"Cycle detected in ResearchDAG {self.dag_id!r} involving node {nid!r}")
            if state[nid] == 2:
                return
            state[nid] = 1
            for dep in by_id[nid].depends_on:
                _visit(dep)
            state[nid] = 2
            order.append(nid)

        for n in self.nodes:
            if state[n.node_id] == 0:
                _visit(n.node_id)
        return order

    @staticmethod
    def _collect_digests(work_dir: Path, rel_paths: Sequence[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for rel in rel_paths:
            digest = sha256_file(work_dir / rel)
            if digest is not None:
                out[rel] = digest
        return out

    def execute(
        self,
        work_dir: str | Path,
        *,
        context: dict[str, Any] | None = None,
        selected_nodes: Sequence[str] | None = None,
        resume: bool = False,
        checkpoint_filename: str = "dag_checkpoint.json",
        on_node_event: NodeEventCallback | None = None,
    ) -> DAGRunReport:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        ckpt_path = wdir / checkpoint_filename
        ctx = dict(context or {})

        order = self.topological_order()
        by_id = self.node_map()
        active_set = set(selected_nodes) if selected_nodes is not None else set(order)
        unknown = active_set - set(by_id.keys())
        if unknown:
            raise ValueError(f"Unknown selected_nodes {sorted(unknown)} for DAG {self.dag_id!r}")

        prior_records: dict[str, NodeExecutionRecord] = {}
        if resume and ckpt_path.is_file():
            try:
                loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
                for k, v in (loaded.get("records") or {}).items():
                    if isinstance(v, Mapping):
                        prior_records[str(k)] = NodeExecutionRecord.from_dict(v)
            except (OSError, ValueError):
                prior_records = {}

        records: dict[str, NodeExecutionRecord] = {}
        upstream_invalidated = False

        def _flush_ckpt(done_flag: bool) -> None:
            payload = {
                "schema_version": "v9-dag-checkpoint/1",
                "dag_id": self.dag_id,
                "track": self.track,
                "updated_at": utc_now_iso(),
                "completed": done_flag,
                "ordered_nodes": order,
                "records": {k: v.to_dict() for k, v in records.items()},
            }
            ckpt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        for nid in order:
            if nid not in active_set:
                continue
            node = by_id[nid]

            # Verify required input files exist before running
            missing_in = [rel for rel in node.required_inputs if not (wdir / rel).is_file()]
            if missing_in:
                err_msg = f"Node {nid!r} missing required input file(s): {missing_in}"
                now = utc_now_iso()
                fail_rec = NodeExecutionRecord(
                    node_id=nid,
                    track=node.track,
                    status="failed",
                    started_at=now,
                    finished_at=now,
                    elapsed_sec=0.0,
                    error=err_msg,
                )
                records[nid] = fail_rec
                if on_node_event is not None:
                    on_node_event(fail_rec)
                _flush_ckpt(False)
                raise FileNotFoundError(err_msg)

            cur_in_digests = self._collect_digests(wdir, node.required_inputs)

            # Resume check: reuse cached node ONLY if not invalidated, inputs match, and all expected outputs match!
            if resume and not upstream_invalidated and nid in prior_records:
                prev = prior_records[nid]
                cur_out_digests = self._collect_digests(wdir, node.expected_outputs)
                outputs_present = all((wdir / rel).is_file() for rel in node.expected_outputs)
                if (
                    prev.status in ("completed", "skipped_cached")
                    and outputs_present
                    and prev.input_digests == cur_in_digests
                    and prev.output_digests == cur_out_digests
                ):
                    now = utc_now_iso()
                    skip_rec = NodeExecutionRecord(
                        node_id=nid,
                        track=node.track,
                        status="skipped_cached",
                        started_at=now,
                        finished_at=now,
                        elapsed_sec=0.0,
                        input_digests=cur_in_digests,
                        output_digests=cur_out_digests,
                        summary=dict(prev.summary),
                    )
                    records[nid] = skip_rec
                    ctx[nid] = dict(prev.summary)
                    if on_node_event is not None:
                        on_node_event(skip_rec)
                    _flush_ckpt(False)
                    continue

            # If this node re-executes during a resumed run, invalidate downstream cached nodes
            if resume and nid in prior_records:
                upstream_invalidated = True

            started = utc_now_iso()
            t0 = time.perf_counter()
            try:
                summary_map = dict(node.handler(wdir, ctx) or {})
            except Exception as exc:
                finished = utc_now_iso()
                fail_rec = NodeExecutionRecord(
                    node_id=nid,
                    track=node.track,
                    status="failed",
                    started_at=started,
                    finished_at=finished,
                    elapsed_sec=time.perf_counter() - t0,
                    input_digests=cur_in_digests,
                    error=f"{type(exc).__name__}: {exc}",
                )
                records[nid] = fail_rec
                if on_node_event is not None:
                    on_node_event(fail_rec)
                _flush_ckpt(False)
                raise

            missing_out = [rel for rel in node.expected_outputs if not (wdir / rel).is_file()]
            if missing_out:
                finished = utc_now_iso()
                err_msg = f"Node {nid!r} finished without producing expected output(s): {missing_out}"
                fail_rec = NodeExecutionRecord(
                    node_id=nid,
                    track=node.track,
                    status="failed",
                    started_at=started,
                    finished_at=finished,
                    elapsed_sec=time.perf_counter() - t0,
                    input_digests=cur_in_digests,
                    summary=summary_map,
                    error=err_msg,
                )
                records[nid] = fail_rec
                if on_node_event is not None:
                    on_node_event(fail_rec)
                _flush_ckpt(False)
                raise RuntimeError(err_msg)

            finished = utc_now_iso()
            out_digests = self._collect_digests(wdir, node.expected_outputs)
            rec = NodeExecutionRecord(
                node_id=nid,
                track=node.track,
                status="completed",
                started_at=started,
                finished_at=finished,
                elapsed_sec=time.perf_counter() - t0,
                input_digests=cur_in_digests,
                output_digests=out_digests,
                summary=summary_map,
            )
            records[nid] = rec
            ctx[nid] = summary_map
            if on_node_event is not None:
                on_node_event(rec)
            _flush_ckpt(False)

        _flush_ckpt(True)
        return DAGRunReport(
            dag_id=self.dag_id,
            track=self.track,
            work_dir=str(wdir),
            completed=True,
            ordered_nodes=tuple(order),
            records=records,
            checkpoint_path=str(ckpt_path),
        )


def build_empirical_dag_plan(
    handlers: Mapping[str, NodeHandler] | None = None,
) -> ResearchDAG:
    """Declarative DAG specification of the QMARS empirical study stages."""
    noop: NodeHandler = lambda _wdir, _ctx: {"status": "planned"}
    h = dict(handlers or {})
    dag = ResearchDAG(dag_id="qmars-empirical-v9", track="empirical")
    stages: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], str], ...] = (
        ("formulate", (), (), ("research_spec.json",), "Formulate research question & verified literature"),
        ("engineer", ("formulate",), ("research_spec.json",), ("data_report.json",), "Extract & validate analytic sample"),
        ("analyze", ("engineer",), ("research_spec.json", "data_report.json"), ("results.json",), "Run certified estimator battery"),
        ("displays_and_claims", ("analyze",), ("results.json", "data_report.json"), ("display_schemas.json", "claim_ledger.json"), "Compile displays & Claim Cards"),
        ("write", ("displays_and_claims",), ("claim_ledger.json",), ("paper.tex",), "Draft locked-\\val{} manuscript"),
        ("verify_and_release", ("write",), ("paper.tex",), ("run_status.json",), "Run Step (d3) PDF repair & release battery"),
    )
    for sid, deps, req_in, exp_out, desc in stages:
        dag.add_node(
            DAGNode(
                node_id=sid,
                track="empirical",
                handler=h.get(sid, noop),
                depends_on=deps,
                required_inputs=req_in if sid in h else (),
                expected_outputs=exp_out if sid in h else (),
                description=desc,
            )
        )
    return dag
