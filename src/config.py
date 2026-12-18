import os

import yaml


_REQUIRED_TOP_KEYS = {"models", "pipeline", "semantic_scholar", "paths"}
_REQUIRED_MODEL_KEYS = {"problem_formulator", "data_engineer", "analyst", "critic", "writer"}

_SANDBOX_DEFAULTS: dict = {
    "enabled": False,
    "image": "edm-ars-sandbox:latest",
    "memory_limit": "4g",
    "cpu_count": 2,
    "network_disabled": True,
    "auto_build": True,
}


def _validate_sandbox_config(config: dict) -> None:
    """Ensure config["sandbox"] exists and has all required keys with defaults."""
    config.setdefault("sandbox", dict(_SANDBOX_DEFAULTS))
    for key, val in _SANDBOX_DEFAULTS.items():
        config["sandbox"].setdefault(key, val)


#: Where LSAR (the separate review-gate repository) lives when the
#: operator has not said. A sibling checkout is the conventional layout;
#: set LSAR_HOME to point anywhere else.
DEFAULT_LSAR_HOME = "../LSAR"


def _expand_env(value):
    """Expand ``${VAR}`` in every string in a nested config structure.

    Paths to the companion LSAR repository differ per machine, so the
    shipped config refers to ``${LSAR_HOME}`` rather than hard-coding one
    checkout's layout. Without this pass those would stay literal and
    fail to resolve.
    """
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _require_lsar_home_when_gated(config: dict) -> None:
    """Raise a message a human can act on when the gate cannot find LSAR."""
    gate = config.get("review_gate") or {}
    if not gate.get("enabled", False):
        return
    home = os.environ.get("LSAR_HOME", "")
    expanded = os.path.expandvars(str(home))
    if not expanded or not os.path.isdir(expanded):
        raise ValueError(
            "review_gate.enabled is true but LSAR_HOME does not point at an "
            f"LSAR checkout (LSAR_HOME={home!r}). Set LSAR_HOME to the LSAR "
            "project root, or set review_gate.enabled: false. The gate needs "
            "the lsar package, its config and its calibration file."
        )
    if not os.path.isdir(os.path.join(expanded, "lsar")):
        raise ValueError(
            f"LSAR_HOME={expanded!r} does not look like the LSAR project "
            "(no lsar/ package inside it)."
        )


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    os.environ.setdefault("LSAR_HOME", DEFAULT_LSAR_HOME)
    config = _expand_env(config)

    # Q9 (owner approval 2026-11-01): fail fast when the gate is enabled and
    # the LSAR checkout is not there. Before this the gate imported nothing,
    # logged "No module named 'lsar'" into pipeline.log, and recorded
    # passed=False score=0.00 -- an absent reviewer indistinguishable from a
    # paper that failed review.
    _require_lsar_home_when_gated(config)

    missing_top = _REQUIRED_TOP_KEYS - set(config.keys())
    if missing_top:
        raise ValueError(f"config.yaml missing required top-level keys: {sorted(missing_top)}")

    missing_models = _REQUIRED_MODEL_KEYS - set(config["models"].keys())
    if missing_models:
        raise ValueError(f"config.yaml missing required model keys: {sorted(missing_models)}")

    _validate_sandbox_config(config)

    # Ensure task_type has a default for backward compatibility
    config["pipeline"].setdefault("task_type", "prediction")

    # Findings memory defaults (opt-in feature)
    config.setdefault("findings_memory", {})
    config["findings_memory"].setdefault("enabled", False)
    config["findings_memory"].setdefault("path", "findings_memory/memory.yaml")
    config["findings_memory"].setdefault("n_candidate_specs", 1)

    # LLM provider defaults
    config.setdefault("llm_provider", "anthropic")
    config.setdefault("claude_backend", "api")
    config.setdefault("claude_cli", {})
    config["claude_cli"].setdefault("max_concurrency", 1)
    config["claude_cli"].setdefault("timeout_sec", 300)
    config["claude_cli"].setdefault("max_retries", 2)
    config["claude_cli"].setdefault("cache_enabled", False)
    config["claude_cli"].setdefault("cache_dir", ".cache/claude_cli_responses")
    config["claude_cli"].setdefault("allow_paid_fallback", False)
    config.setdefault("minimax", {})
    config["minimax"].setdefault("base_url", "https://api.minimax.io/anthropic")
    _default_minimax_models = {
        "problem_formulator": "MiniMax-M2.5",
        "data_engineer": "MiniMax-M2.5",
        "analyst": "MiniMax-M2.5",
        "critic": "MiniMax-M2.5",
        "writer": "MiniMax-M2.5",
    }
    config["minimax"].setdefault("models", _default_minimax_models)

    return config
