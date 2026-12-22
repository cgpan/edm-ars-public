"""Typed contracts and deterministic hashing primitives for the QMARS Unified Kernel."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

StudyTrack = Literal["methodology", "empirical", "meta_analysis", "hybrid"]
NodeStatus = Literal["pending", "running", "completed", "skipped_cached", "failed"]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes((text or "").encode("utf-8"))


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_text(canonical)


@dataclass(frozen=True)
class NodeExecutionRecord:
    """Immutable audit record of one executed or resumed DAG node."""

    node_id: str
    track: StudyTrack
    status: NodeStatus
    started_at: str
    finished_at: str
    elapsed_sec: float
    input_digests: dict[str, str] = field(default_factory=dict)
    output_digests: dict[str, str] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "track": self.track,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "input_digests": dict(self.input_digests),
            "output_digests": dict(self.output_digests),
            "summary": dict(self.summary),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeExecutionRecord:
        return cls(
            node_id=str(data["node_id"]),
            track=data.get("track", "methodology"),  # type: ignore[arg-type]
            status=data.get("status", "completed"),  # type: ignore[arg-type]
            started_at=str(data.get("started_at") or ""),
            finished_at=str(data.get("finished_at") or ""),
            elapsed_sec=float(data.get("elapsed_sec") or 0.0),
            input_digests=dict(data.get("input_digests") or {}),
            output_digests=dict(data.get("output_digests") or {}),
            summary=dict(data.get("summary") or {}),
            error=data.get("error"),
        )


@dataclass(frozen=True)
class DAGRunReport:
    """Summary returned after executing a `ResearchDAG`."""

    dag_id: str
    track: StudyTrack
    work_dir: str
    completed: bool
    ordered_nodes: tuple[str, ...]
    records: dict[str, NodeExecutionRecord]
    checkpoint_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dag_id": self.dag_id,
            "track": self.track,
            "work_dir": self.work_dir,
            "completed": self.completed,
            "ordered_nodes": list(self.ordered_nodes),
            "records": {k: v.to_dict() for k, v in self.records.items()},
            "checkpoint_path": self.checkpoint_path,
        }
