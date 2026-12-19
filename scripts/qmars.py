#!/usr/bin/env python
"""Thin script wrapper for QMARS (`python scripts/qmars.py ...` == `python -m qmars ...`)."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = str(Path(__file__).resolve().parent)
ROOT = str(Path(__file__).resolve().parents[1])
sys.path = [ROOT] + [p for p in sys.path if str(Path(p or ".").resolve()) not in {SCRIPT_DIR, ROOT}]

from qmars.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
