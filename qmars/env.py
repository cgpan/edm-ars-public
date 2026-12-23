"""Environment variable resolution for QMARS with QMAR_HOME / legacy EDM_ARS_* / LSAR_HOME fallback."""
from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping

ENV_FALLBACK_MAP: dict[str, str] = {
    "QMAR_HOME": "QMARS_LSAR_HOME",
    "QMARS_CACHE_DIR": "EDM_ARS_CACHE_DIR",
    "QMARS_FINDINGS_MEMORY": "EDM_ARS_FINDINGS_MEMORY",
    "QMARS_CONFIG": "EDM_ARS_CONFIG",
    "QMARS_LSAR_HOME": "LSAR_HOME",
    "QMARS_R_HELPERS": "EDM_ARS_R_HELPERS",
    "QMARS_RSCRIPT": "EDM_ARS_RSCRIPT",
    "QMARS_R_IMAGE": "EDM_ARS_R_IMAGE",
    "QMARS_ALLOW_HOST_FALLBACK": "EDM_ARS_ALLOW_HOST_FALLBACK",
}

_QMAR_HOME_CHAIN: tuple[str, ...] = ("QMAR_HOME", "QMARS_LSAR_HOME", "LSAR_HOME")


def resolve_legacy_key(qmars_key: str, legacy_key: str | None = None) -> str | None:
    """Resolve the legacy `EDM_ARS_*` / `LSAR_HOME` counterpart for a `QMARS_*` variable."""
    if legacy_key:
        return legacy_key
    if qmars_key in ENV_FALLBACK_MAP:
        return ENV_FALLBACK_MAP[qmars_key]
    if qmars_key.startswith("QMARS_"):
        return "EDM_ARS_" + qmars_key[len("QMARS_") :]
    return None


def get_env(
    qmars_key: str,
    legacy_key: str | None = None,
    default: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Read `qmars_key` first, falling back transparently to `legacy_key` / `EDM_ARS_*`."""
    env = os.environ if environ is None else environ
    if qmars_key in _QMAR_HOME_CHAIN and legacy_key is None:
        for k in _QMAR_HOME_CHAIN:
            v = env.get(k)
            if v is not None and v != "":
                return v
        return default
    primary = env.get(qmars_key)
    if primary is not None and primary != "":
        return primary
    fb_key = resolve_legacy_key(qmars_key, legacy_key)
    if fb_key:
        legacy_val = env.get(fb_key)
        if legacy_val is not None and legacy_val != "":
            return legacy_val
    return default


def sync_legacy_env(environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Synchronize `QMARS_*` and legacy `EDM_ARS_*` / `LSAR_HOME` variables in-place.

    - When a user sets `QMARS_*`, internal legacy V7 modules reading `EDM_ARS_*` / `LSAR_HOME`
      automatically receive the `QMARS_*` value (`QMARS_*` wins on conflict).
    - When only the legacy `EDM_ARS_*` / `LSAR_HOME` variable is set, `QMARS_*` mirrors it.
    """
    env = os.environ if environ is None else environ
    synced: dict[str, str] = {}

    # 3-way synchronization: QMAR_HOME -> QMARS_LSAR_HOME -> LSAR_HOME
    qmar_winner = next(
        (env[k] for k in _QMAR_HOME_CHAIN if env.get(k) is not None and env.get(k) != ""),
        None,
    )
    if qmar_winner is not None:
        for k in _QMAR_HOME_CHAIN:
            if env.get(k) != qmar_winner:
                env[k] = qmar_winner
                synced[k] = qmar_winner

    pairs: dict[str, str] = {
        k: v for k, v in ENV_FALLBACK_MAP.items() if k not in {"QMAR_HOME", "QMARS_LSAR_HOME"}
    }
    for key in list(env.keys()):
        if key.startswith("QMARS_") and key not in pairs:
            fb = resolve_legacy_key(key)
            if fb:
                pairs[key] = fb

    for q_key, l_key in pairs.items():
        q_val = env.get(q_key)
        l_val = env.get(l_key)
        if q_val is not None and q_val != "":
            if l_val != q_val:
                env[l_key] = q_val
                synced[l_key] = q_val
        elif l_val is not None and l_val != "":
            env[q_key] = l_val
            synced[q_key] = l_val

    return synced
