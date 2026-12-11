"""SPSS file helpers (Phase 1j batch 55a; the dataset stage's part 2).

``pyreadstat`` is imported lazily inside the functions that read an SPSS file,
never at module level, so that the CSV path's imports stay as they are.
"""
from __future__ import annotations

import os


def spss_kind(path: str | os.PathLike[str] | None) -> str | None:
    """Return ``"sav"`` or ``"zsav"`` from the file name's lower-cased suffix, else None."""
    if not path:
        return None
    suffix = os.path.splitext(os.fspath(path))[1].lower()
    if suffix == ".sav":
        return "sav"
    if suffix == ".zsav":
        return "zsav"
    return None


def sav_header(path: str | os.PathLike[str]) -> list[str]:
    """Return the column names of an SPSS ``.sav`` or ``.zsav`` file without reading rows."""
    import pyreadstat

    _, meta = pyreadstat.read_sav(
        os.fspath(path),
        metadataonly=True,
        user_missing=True,
    )
    return list(meta.column_names)
