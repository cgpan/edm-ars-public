"""QMARS Unified Kernel (`qmars/kernel/`) — shared DAG, multi-provider LLM router, sandbox & skills."""
from __future__ import annotations

from qmars.kernel.contracts import (
    DAGRunReport,
    NodeExecutionRecord,
    NodeStatus,
    StudyTrack,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    utc_now_iso,
)
from qmars.kernel.dag import DAGNode, ResearchDAG, build_empirical_dag_plan
from qmars.kernel.llm import UnifiedLLMRouter
from qmars.kernel.sandbox_runner import SandboxScriptResult, UnifiedSandboxRunner
from qmars.kernel.skill_bridge import (
    compose_meta_analysis_skills_for_stage,
    compose_methodology_skills_for_stage,
)

KERNEL_VERSION = "12.0.0"

__all__ = [
    "KERNEL_VERSION",
    "DAGNode",
    "DAGRunReport",
    "NodeExecutionRecord",
    "NodeStatus",
    "ResearchDAG",
    "SandboxScriptResult",
    "StudyTrack",
    "UnifiedLLMRouter",
    "UnifiedSandboxRunner",
    "build_empirical_dag_plan",
    "compose_meta_analysis_skills_for_stage",
    "compose_methodology_skills_for_stage",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "sha256_text",
    "utc_now_iso",
]
