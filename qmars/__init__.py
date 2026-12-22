"""QMARS — Quantitative Methods Automated Research System (Version 9).

Primary Python package and CLI namespace (`python -m qmars`), supporting:
- Unified empirical & methodological research discovery, confirmation, execution & verification
  (`discover`, `confirm`, `run`, `status`, `verify-pipeline`, `spawn-methods`)
- Full empirical 12-state research pipeline (`empirical`)
- Automated unseen-dataset onboarding (`onboard`)
- Transparent `QMARS_*` -> `EDM_ARS_*` / `LSAR_HOME` environment variable fallback.
"""
from __future__ import annotations

from qmars.env import ENV_FALLBACK_MAP, get_env, sync_legacy_env

__version__ = "12.0.0"
SYSTEM_NAME = "QMARS"
SYSTEM_FULL_NAME = "Quantitative Methods Automated Research System"

__all__ = [
    "ENV_FALLBACK_MAP",
    "SYSTEM_FULL_NAME",
    "SYSTEM_NAME",
    "__version__",
    "get_env",
    "sync_legacy_env",
]
