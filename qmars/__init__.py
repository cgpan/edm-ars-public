"""QMARS — Quantitative Methods Automated Research System (Version 8).

Primary Python package and CLI namespace (`python -m qmars`), supporting:
- Prompt-driven quantitative methodology research (`discover`, `confirm`, `run`, `status`)
- Full V7 empirical 12-state research pipeline (`empirical`)
- Automated unseen-dataset onboarding (`onboard`)
- Transparent `QMARS_*` -> `EDM_ARS_*` / `LSAR_HOME` environment variable fallback.
"""
from __future__ import annotations

from qmars.env import ENV_FALLBACK_MAP, get_env, sync_legacy_env

__version__ = "8.0.0-dev"
SYSTEM_NAME = "QMARS"
SYSTEM_FULL_NAME = "Quantitative Methods Automated Research System"

__all__ = [
    "__version__",
    "SYSTEM_NAME",
    "SYSTEM_FULL_NAME",
    "ENV_FALLBACK_MAP",
    "get_env",
    "sync_legacy_env",
]
