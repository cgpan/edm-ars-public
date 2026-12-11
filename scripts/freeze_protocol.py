#!/usr/bin/env python
"""Freeze a Phase 2 simulation protocol (brief section 8).

Reads a protocol JSON, validates it against src/research/protocol.py, and
writes <name>.frozen.json with the digest. Refuses to write when the protocol
is incomplete -- a frozen protocol that is missing its ADEMP components is
worse than no protocol, because it looks binding.

Usage:
    python scripts/freeze_protocol.py protocol.json [--name NAME] [--out DIR]

A protocol JSON needs title, gap_type, ademp{aims, data_generating_mechanism,
estimands, methods}, performance_measures[{measure, target_mcse,
assumed_value}], seeds, software, gap_memo_sha256.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.research.protocol import (  # noqa: E402
    ProtocolError,
    protocol_from_dict,
    render_protocol,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", help="path to the protocol JSON")
    parser.add_argument("--name", default=None, help="output stem (default: input stem)")
    parser.add_argument("--out", default=".", help="output directory")
    parser.add_argument("--check", default=None,
                        help="verify an existing frozen digest instead of writing")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    try:
        protocol = protocol_from_dict(data)
    except ProtocolError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    digest = protocol.digest()
    if args.check is not None:
        if args.check != digest:
            print(
                "MISMATCH: the protocol has changed since it was frozen.\n"
                f"  frozen: {args.check}\n  now:    {digest}",
                file=sys.stderr,
            )
            return 1
        print(f"frozen digest verified: {digest}")
        return 0

    stem = args.name or Path(args.protocol).stem
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = protocol.frozen_record()
    target = out_dir / f"{stem}.frozen.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.frozen.md").write_text(render_protocol(protocol), encoding="utf-8")
    print(f"protocol frozen: {target}")
    print(f"sha256: {digest}")
    print(f"replications: {protocol.replications}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
