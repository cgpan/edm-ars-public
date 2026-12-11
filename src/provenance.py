"""Run provenance for run_status.json (Phase 1e section 7).

Every evaluation cell must record: the git SHA of the frozen code, the sandbox
image digest, and the locked-spec hash. The owner's rule is "no code changes
during the batch" - run_status.json has to make that checkable per cell, not
just per report.

No subprocess here: the repo's coding rules restrict subprocess.run() to
src/sandbox.py, so the git SHA is read from the git files directly and the
image digest from the docker SDK (the same SDK src/sandbox.py uses).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def git_sha(root: Optional[Path] = None) -> Optional[str]:
    """HEAD commit SHA read from .git without a subprocess."""
    base = Path(root or _PROJECT_ROOT)
    git_dir = base / ".git"
    if git_dir.is_file():
        # Worktree: .git is a file pointing at the real git dir.
        try:
            text = git_dir.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if text.lower().startswith("gitdir:"):
            git_dir = (base / text.split(":", 1)[1].strip()).resolve()
    head_path = git_dir / "HEAD"
    try:
        head = head_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        for candidate in (git_dir / ref, git_dir / "refs" / "heads" / ref.split("heads/", 1)[-1]):
            try:
                sha = candidate.read_text(encoding="utf-8").strip()
                if len(sha) >= 7:
                    return sha
            except OSError:
                continue
        packed = git_dir / "packed-refs"
        try:
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith(("#", "^")):
                    sha, _, name = line.partition(" ")
                    if name.strip() == ref:
                        return sha.strip()
        except OSError:
            return None
        return None
    return head or None


def image_digest(image: str) -> Optional[str]:
    """Local docker image ID (content digest) without docker commit assumptions."""
    try:
        import docker  # type: ignore[import-not-found]

        client = docker.from_env()
        return client.images.get(image).id
    except Exception:  # noqa: BLE001 - provenance is recorded, never blocking
        return None
    finally:
        try:
            import docker  # type: ignore[import-not-found]

            docker.from_env().close()
        except Exception:  # noqa: BLE001
            pass


def spec_hash(spec: Any) -> Optional[str]:
    """Stable sha256 of the locked research spec (sorted JSON)."""
    if not isinstance(spec, dict):
        return None
    try:
        payload = json.dumps(spec, sort_keys=True, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> Optional[str]:
    """sha256 of a file, or None when it cannot be read."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def style_detector_hash(config: dict, root: Optional[Path] = None) -> dict:
    """The prose style detector's identity: the calibration file and its code.

    Phase 1f section 8: the detector hash is recorded in every run_status.json
    so "the detector was frozen before the batch" is checkable per cell, not
    only in the report. The calibration file is named by config; the detector
    code is the module that scores the text. Either being absent is recorded as
    None rather than guessed.
    """
    base = Path(root or _PROJECT_ROOT)
    verification = (config or {}).get("verification") or {}
    style_cfg = verification.get("style_pass") or {}
    calibration_path = str(style_cfg.get("calibration_path") or "")
    resolved = calibration_path
    if calibration_path and not os.path.isabs(calibration_path):
        resolved = str(base / calibration_path)
    return {
        "calibration_path": calibration_path or None,
        "calibration_sha256": file_sha256(resolved) if resolved else None,
        "code_path": "src/prose_style.py",
        "code_sha256": file_sha256(base / "src" / "prose_style.py"),
        "style_pass_sha256": file_sha256(base / "src" / "style_pass.py"),
    }


def spec_file_sha256(path: Any) -> Optional[str]:
    """sha256 of the locked spec FILE the cell was launched with (Phase 1h).

    The content hash in locked_spec_sha256 is the canonicalised dict; the
    file hash is the bytes the runner passed and the batch manifest also
    records, so a cell's spec can be matched to runs/heldout/manifest.json
    without a pipeline module reading runs/heldout/.
    """
    if not path:
        return None
    return file_sha256(str(path))


def detector_freeze_hash(
    config: dict, root: Optional[Path] = None
) -> dict:
    """The active prose-detector freeze record, read at run time.

    Phase 1h section 7: every run_status.json records the detector hash from
    the active freeze file, never a constant. The freeze file is named by
    config (verification.style_pass.detector_freeze_path); when the config
    names only the calibration file, the sibling *_freeze.json is used if it
    exists. A missing freeze record is None, never a guess.
    """
    base = Path(root or _PROJECT_ROOT)
    verification = (config or {}).get("verification") or {}
    style_cfg = verification.get("style_pass") or {}
    named = str(style_cfg.get("detector_freeze_path") or style_cfg.get("freeze_path") or "")
    candidates: list[str] = [named] if named else []
    calibration = str(style_cfg.get("calibration_path") or "")
    if not named and calibration:
        sibling = calibration.replace("_calibration", "_freeze")
        if sibling != calibration:
            candidates.append(sibling)
    for candidate in candidates:
        resolved = candidate if os.path.isabs(candidate) else str(base / candidate)
        try:
            payload = json.loads(Path(resolved).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        files = payload.get("files") or {}
        return {
            "path": candidate,
            "sha256": file_sha256(resolved),
            "detector_sha256": payload.get("detector_sha256"),
            "files": {
                str(name): str((record or {}).get("sha256") or "")
                for name, record in files.items()
                if isinstance(record, dict)
            },
        }
    return {
        "path": named or None,
        "sha256": None,
        "detector_sha256": None,
        "files": {},
    }


def build_provenance(
    config: dict,
    *,
    locked_spec: Any = None,
    research_spec: Any = None,
    locked_spec_path: Any = None,
    root: Optional[Path] = None,
    run_registry: Any = None,
) -> dict:
    """The provenance block written into every run_status.json.

    Phase 1h: spec_sha256 is the sha256 of the locked spec FILE the cell was
    launched with; detector_sha256 is read from the active detector-freeze
    file at run time (run_status records where it came from).

    Phase 1j batch 54a: ``run_registry`` is the run's own registry record
    (``ctx.run_registry``), written under that key only when the run holds
    one; a run without one gets the same keys as before.
    """
    sandbox_cfg = (config or {}).get("sandbox") or {}
    image = str(sandbox_cfg.get("image") or "")
    detector = detector_freeze_hash(config, root)
    provenance = {
        "git_sha": git_sha(root),
        "image": image,
        "image_digest": image_digest(image) if image else None,
        "locked_spec_sha256": spec_hash(locked_spec),
        "spec_sha256": spec_file_sha256(locked_spec_path),
        "locked_spec_path": str(locked_spec_path) if locked_spec_path else None,
        "research_spec_sha256": spec_hash(research_spec),
        "detector_sha256": detector.get("detector_sha256"),
        "detector_freeze": detector,
        # Phase 1f section 8: the prose detector's frozen identity.
        "style_detector": style_detector_hash(config, root),
    }
    if run_registry:
        provenance["run_registry"] = dict(run_registry)
    return provenance
