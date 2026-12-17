"""Methodological -> Empirical Certified Estimator Registry (`qmars/estimators/registry.py` — V9 M5).

Allows an estimator arm that passes frozen-protocol verification, `SanityOracle` consistency,
nominal baseline coverage adequacy (`>= 0.90`), and AST portability/safety checks in a
methodological study to be registered as a versioned, SHA-256-pinned estimator plugin
executable inside `qmars empirical` sensitivity batteries.
"""
from __future__ import annotations

import ast
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qmars.kernel.contracts import sha256_file, utc_now_iso
from qmars.kernel.sandbox_runner import UnifiedSandboxRunner
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sanity_oracle import (
    evaluate_sanity_on_results,
    select_baseline_dgp_id,
)
from src.sandbox import check_portability, check_silent_misbehaviour

REPO_ROOT = Path(__file__).resolve().parents[2]

_FORBIDDEN_PLUGIN_IMPORTS: frozenset[str] = frozenset(
    {"requests", "urllib", "http", "socket", "subprocess", "openai", "anthropic", "httpx", "aiohttp"}
)


@dataclass(frozen=True)
class CertifiedEstimatorRecord:
    """Immutable metadata & cryptographic code pin for one certified estimator plugin."""

    estimator_id: str
    display_name: str
    source_study_id: str
    arm_id: str
    protocol_sha256: str
    plugin_rel_path: str
    entrypoint_fn: str
    code_sha256: str
    applicable_task_types: tuple[str, ...]
    baseline_dgp_id: str
    baseline_coverage: float
    winning_regime: str
    non_win_regime: str
    certified_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator_id": self.estimator_id,
            "display_name": self.display_name,
            "source_study_id": self.source_study_id,
            "arm_id": self.arm_id,
            "protocol_sha256": self.protocol_sha256,
            "plugin_rel_path": self.plugin_rel_path,
            "entrypoint_fn": self.entrypoint_fn,
            "code_sha256": self.code_sha256,
            "applicable_task_types": list(self.applicable_task_types),
            "baseline_dgp_id": self.baseline_dgp_id,
            "baseline_coverage": round(self.baseline_coverage, 6),
            "winning_regime": self.winning_regime,
            "non_win_regime": self.non_win_regime,
            "certified_at": self.certified_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CertifiedEstimatorRecord:
        return cls(
            estimator_id=str(data["estimator_id"]),
            display_name=str(data.get("display_name") or data["estimator_id"]),
            source_study_id=str(data.get("source_study_id") or ""),
            arm_id=str(data.get("arm_id") or ""),
            protocol_sha256=str(data.get("protocol_sha256") or ""),
            plugin_rel_path=str(data["plugin_rel_path"]),
            entrypoint_fn=str(data.get("entrypoint_fn") or "estimate_on_dataframe"),
            code_sha256=str(data["code_sha256"]),
            applicable_task_types=tuple(str(t) for t in (data.get("applicable_task_types") or ("causal_soo",))),
            baseline_dgp_id=str(data.get("baseline_dgp_id") or ""),
            baseline_coverage=float(data.get("baseline_coverage") or 0.0),
            winning_regime=str(data.get("winning_regime") or ""),
            non_win_regime=str(data.get("non_win_regime") or ""),
            certified_at=str(data.get("certified_at") or ""),
        )


def _validate_plugin_ast(code: str, entrypoint_fn: str) -> list[str]:
    issues: list[str] = []
    for p in check_portability(code):
        issues.append(f"PORTABILITY: {p}")
    for m in check_silent_misbehaviour(code):
        issues.append(f"SILENT_MISBEHAVIOUR: {m}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError in estimator plugin: {exc}"]

    fn_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            fn_names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_PLUGIN_IMPORTS:
                    issues.append(f"Forbidden import in estimator plugin: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _FORBIDDEN_PLUGIN_IMPORTS:
            issues.append(f"Forbidden import-from in estimator plugin: {node.module!r}")

    if entrypoint_fn not in fn_names:
        issues.append(f"Plugin script must define entrypoint function `{entrypoint_fn}(df, spec)`.")
    return issues


class CertifiedEstimatorRegistry:
    """Fail-closed registry storing SHA-256-pinned estimator plugins certified by methodological studies."""

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.manifest_path = self.registry_dir / "certified_estimators.json"
        self.plugins_dir = self.registry_dir / "plugins"
        self._records: dict[str, CertifiedEstimatorRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.manifest_path.is_file():
            return
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        for k, v in (raw.get("estimators") or {}).items():
            if isinstance(v, Mapping):
                self._records[str(k)] = CertifiedEstimatorRecord.from_dict(v)

    def _save(self) -> None:
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "v9-certified-estimator-registry/1",
            "updated_at": utc_now_iso(),
            "estimators": {k: v.to_dict() for k, v in sorted(self._records.items())},
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def list_estimators(self, *, task_type: str | None = None) -> list[CertifiedEstimatorRecord]:
        items = list(self._records.values())
        if task_type is not None:
            items = [r for r in items if task_type in r.applicable_task_types]
        return sorted(items, key=lambda r: r.estimator_id)

    def get(self, estimator_id: str) -> CertifiedEstimatorRecord:
        if estimator_id not in self._records:
            raise KeyError(f"Unknown certified estimator {estimator_id!r}. Registered: {sorted(self._records)}")
        return self._records[estimator_id]

    def verify_estimator_integrity(self, estimator_id: str) -> bool:
        rec = self.get(estimator_id)
        plugin_p = self.registry_dir / rec.plugin_rel_path
        live_sha = sha256_file(plugin_p)
        return bool(live_sha is not None and live_sha == rec.code_sha256)

    def register_from_methodological_study(
        self,
        candidate_dir: str | Path,
        *,
        arm_id: str,
        estimator_id: str,
        plugin_script_path: str | Path,
        entrypoint_fn: str = "estimate_on_dataframe",
        display_name: str | None = None,
        applicable_task_types: Sequence[str] = ("causal_soo",),
        study_id: str | None = None,
        min_baseline_coverage: float = 0.90,
        require_confirmatory_replications: bool = False,
    ) -> CertifiedEstimatorRecord:
        """Fail-closed certification gate registering an estimator arm from a methodological study."""
        cdir = Path(candidate_dir)
        fp_path = cdir / "frozen_protocol.json"
        res_path = cdir / "results.json"
        if not fp_path.is_file() or not res_path.is_file():
            raise FileNotFoundError(f"Methodological study at {cdir} must have frozen_protocol.json and results.json.")

        raw_fp = json.loads(fp_path.read_text(encoding="utf-8"))
        proto_dict = raw_fp["protocol"] if isinstance(raw_fp.get("protocol"), dict) else raw_fp
        proto = protocol_from_dict(proto_dict)
        proto_sha = str(raw_fp.get("protocol_sha256") or "")
        if not verify_frozen(proto, proto_sha):
            raise ValueError("Certification refused: frozen_protocol.json failed verify_frozen() SHA-256 check.")

        res_obj = json.loads(res_path.read_text(encoding="utf-8"))
        if str(res_obj.get("protocol_sha256") or "") != proto_sha:
            raise ValueError("Certification refused: results.json protocol_sha256 does not match frozen_protocol.json.")

        if require_confirmatory_replications or (cdir / "paper.pdf").is_file():
            r_exec = int(res_obj.get("replications_executed") or 0)
            if r_exec < int(proto.replications):
                raise ValueError(
                    f"Certification refused: underpowered exploratory run ({r_exec} < frozen confirmatory target {proto.replications} replications)."
                )

        # Check SanityOracle
        sanity_p = cdir / "sanity_oracle_report.json"
        if sanity_p.is_file():
            s_rep = json.loads(sanity_p.read_text(encoding="utf-8"))
            if not s_rep.get("passed"):
                raise ValueError("Certification refused: sanity_oracle_report.json did not pass.")
        else:
            s_eval = evaluate_sanity_on_results(res_obj)
            if not s_eval.passed:
                raise ValueError(
                    f"Certification refused: SanityOracle found {len(s_eval.violations)} error violation(s)."
                )

        # Check baseline coverage adequacy for `arm_id`
        sim_cells = res_obj.get("simulation_cells") or {}
        if not isinstance(sim_cells, Mapping) or not sim_cells:
            raise ValueError("Certification refused: results.json contains no simulation_cells.")
        base_dgp = select_baseline_dgp_id(sim_cells)
        base_arm_map = sim_cells.get(base_dgp) or {}
        if not isinstance(base_arm_map, Mapping) or arm_id not in base_arm_map:
            raise ValueError(f"Certification refused: arm {arm_id!r} not found in baseline cell {base_dgp!r}.")
        base_cov = float((base_arm_map[arm_id] or {}).get("coverage") or 0.0)
        if base_cov < min_baseline_coverage:
            raise ValueError(
                f"Certification refused: arm {arm_id!r} has baseline coverage {base_cov:.3f} < {min_baseline_coverage:.2f}."
            )

        # Validate plugin AST & copy into registry `plugins/`
        src_script = Path(plugin_script_path)
        if not src_script.is_file():
            raise FileNotFoundError(f"Plugin script not found: {src_script}")
        code_txt = src_script.read_text(encoding="utf-8")
        ast_issues = _validate_plugin_ast(code_txt, entrypoint_fn)
        if ast_issues:
            raise ValueError(f"Certification refused due to plugin AST violations: {'; '.join(ast_issues)}")

        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        clean_eid = estimator_id.strip()
        rel_plug = f"plugins/{clean_eid}.py"
        dest_plug = self.registry_dir / rel_plug
        shutil.copy2(src_script, dest_plug)
        code_sha = sha256_file(dest_plug)
        assert code_sha is not None

        # Extract winning & non-win regimes
        pw = res_obj.get("pairwise_comparisons") if isinstance(res_obj.get("pairwise_comparisons"), list) else []
        wins = [
            str(c.get("dgp_id"))
            for c in pw
            if isinstance(c, Mapping)
            and c.get("metric") == "rmse"
            and c.get("exceeds_2mcse") is True
            and c.get("winner") == arm_id
        ]
        non_wins = [
            str(c.get("dgp_id"))
            for c in pw
            if isinstance(c, Mapping)
            and c.get("metric") == "rmse"
            and (c.get("exceeds_2mcse") is False or c.get("winner") != arm_id)
        ]

        rec = CertifiedEstimatorRecord(
            estimator_id=clean_eid,
            display_name=display_name or clean_eid.replace("_", " ").title(),
            source_study_id=study_id or cdir.name,
            arm_id=arm_id,
            protocol_sha256=proto_sha,
            plugin_rel_path=rel_plug,
            entrypoint_fn=entrypoint_fn,
            code_sha256=code_sha,
            applicable_task_types=tuple(str(t) for t in applicable_task_types),
            baseline_dgp_id=base_dgp,
            baseline_coverage=base_cov,
            winning_regime=", ".join(dict.fromkeys(wins)) or base_dgp,
            non_win_regime=", ".join(dict.fromkeys(non_wins)) or "baseline tie regime",
            certified_at=utc_now_iso(),
        )
        self._records[clean_eid] = rec
        self._save()
        return rec

    def execute_on_empirical_csv(
        self,
        estimator_id: str,
        *,
        data_csv_path: str | Path,
        spec_payload: Mapping[str, Any],
        work_dir: str | Path,
        timeout_s: int = 120,
    ) -> dict[str, Any]:
        """Verify SHA-256 pin of `estimator_id` and execute it on `data_csv_path` via `UnifiedSandboxRunner`."""
        rec = self.get(estimator_id)
        if not self.verify_estimator_integrity(estimator_id):
            raise RuntimeError(
                f"Tamper detected: certified estimator plugin {rec.plugin_rel_path!r} failed SHA-256 integrity check!"
            )

        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        plugin_abs = (self.registry_dir / rec.plugin_rel_path).resolve()
        spec_p = wdir / f"_plugin_spec_{estimator_id}.json"
        out_p = wdir / f"_plugin_out_{estimator_id}.json"
        driver_p = wdir / f"_run_certified_{estimator_id}.py"
        spec_p.write_text(json.dumps(dict(spec_payload), indent=2), encoding="utf-8")

        driver_code = (
            "import importlib.util, json, sys\n"
            "import pandas as pd\n"
            f"spec_mod = importlib.util.spec_from_file_location('cert_plug', {str(plugin_abs)!r})\n"
            "mod = importlib.util.module_from_spec(spec_mod)\n"
            "spec_mod.loader.exec_module(mod)\n"
            f"fn = getattr(mod, {rec.entrypoint_fn!r})\n"
            "df = pd.read_csv(sys.argv[1])\n"
            "cfg = json.loads(open(sys.argv[2], encoding='utf-8').read())\n"
            "res = fn(df, cfg)\n"
            "open(sys.argv[3], 'w', encoding='utf-8').write(json.dumps(res, indent=2))\n"
        )
        driver_p.write_text(driver_code, encoding="utf-8")
        runner = UnifiedSandboxRunner(REPO_ROOT)
        run_res = runner.run_python_script(
            driver_p,
            [str(Path(data_csv_path).resolve()), str(spec_p.resolve()), str(out_p.resolve())],
            work_dir=wdir,
            timeout_s=timeout_s,
            read_only_data_path=data_csv_path,
        )
        if run_res.returncode != 0 or not out_p.is_file():
            raise RuntimeError(
                f"Certified estimator {estimator_id!r} execution failed (rc={run_res.returncode}): {run_res.stderr[-600:]}"
            )
        est_out = json.loads(out_p.read_text(encoding="utf-8"))
        return {
            "estimator_id": rec.estimator_id,
            "display_name": rec.display_name,
            "source_study_id": rec.source_study_id,
            "protocol_sha256": rec.protocol_sha256,
            "code_sha256": rec.code_sha256,
            "execution_backend": run_res.backend,
            "result": est_out,
        }
