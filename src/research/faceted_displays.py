"""QMARS Version 11 (`v11.0.0`) Milestone M2: 2D Faceted Small-Multiples Conditioning Lattice
Graphics & Deterministic PyMuPDF (`fitz`) Vector Visual Geometry Gate (`$0.00` API spend).

Addresses Post-V10 Bottleneck B2:
  1. Plots **100% of evaluated factorial scenarios** (`12--100` cells, never truncated to `[:10]`)
     using 2D `Row x Col` small-multiples conditioning panels (when `>= 2` crossed factors are
     parsed) or clean horizontal Cleveland dot-and-whisker grids (when scenarios are 1D/irregular),
     eliminating rotated x-tick label collisions and caption-vs-figure scenario count mismatches.
  2. `audit_pdf_visual_geometry`: uses `PyMuPDF` (`fitz`) to inspect rendered vector `.pdf` figures
     at `$0.00` API cost for text-span bounding-box collisions, page-boundary clipping, raw
     `snake_case`/token leaks (`phi0p5`, `arm_a_`, `icc0_1`), and caption overclaims.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.research.archetypes import _humanize_plot_text

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#333333",
)
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "P", "X", "v")

_RAW_CODE_LEAK_RE = re.compile(
    r"\b(?:arm_[a-z]_[a-z0-9_]+|phi\d+p\d+|(?:icc|cv|rel|rho)\d+_\d+|DID_GAP_CHANGE|expect:\s*ba)\b",
    re.IGNORECASE,
)

_FACTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Mechanism", re.compile(r"(?:^|_)(mcar|mar|mnar|null|homog|heterog)(?=$|_)", re.IGNORECASE)),
    ("G", re.compile(r"(?:^|_)[gj](\d+)(?=$|_)", re.IGNORECASE)),
    ("K", re.compile(r"(?:^|_)k(\d+)(?=$|_)", re.IGNORECASE)),
    ("PSU/Stratum", re.compile(r"(?:^|_)nh(\d+)(?=$|_)", re.IGNORECASE)),
    ("N", re.compile(r"(?:^|_)n(\d+)(?=$|_)", re.IGNORECASE)),
    ("T", re.compile(r"(?:^|_)t(\d+)(?=$|_)", re.IGNORECASE)),
    ("ICC", re.compile(r"(?:^|_)icc(\d+(?:_\d+)?)(?=$|_)", re.IGNORECASE)),
    ("CV", re.compile(r"(?:^|_)cv(\d+(?:_\d+)?)(?=$|_)", re.IGNORECASE)),
    ("Rel", re.compile(r"(?:^|_)r(60|70|75|80|85|90|95)(?=$|_)", re.IGNORECASE)),
    ("Miss", re.compile(r"(?:^|_)(?:miss|r)(10|15|20|25|30|40|50)(?=$|_)", re.IGNORECASE)),
    ("AR", re.compile(r"(?:^|_)phi(\d+(?:p\d+|_\d+)?)(?=$|_)", re.IGNORECASE)),
    ("ICS", re.compile(r"(?:^|_)ics(\d+(?:_\d+)?)(?=$|_)", re.IGNORECASE)),
    ("Omit", re.compile(r"(?:^|_)d(\d+)(?=$|_)", re.IGNORECASE)),
    ("InfWt", re.compile(r"(?:^|_)inf(\d+)(?=$|_)", re.IGNORECASE)),
    ("Rho", re.compile(r"(?:^|_)rho(\d+(?:p\d+|_\d+)?)(?=$|_)", re.IGNORECASE)),
    ("Tau", re.compile(r"(?:^|_)tau(\d+(?:p\d+|_\d+)?)(?=$|_)", re.IGNORECASE)),
    ("Sel", re.compile(r"(?:^|_)(?:sel|pub)(none|mod|sev|null|moderate|severe|\d+)(?=$|_)", re.IGNORECASE)),
    ("Imbalance", re.compile(r"(?:^|_)(bal|balanced|logn|giants|unbal)(?=$|_)", re.IGNORECASE)),
)


def _decode_factor_value(fname: str, raw_val: str) -> tuple[str, float]:
    rv = raw_val.strip()
    low = rv.lower()
    if fname == "Mechanism":
        order = {"null": 0.0, "mcar": 1.0, "mar": 2.0, "mnar": 3.0, "homog": 0.0, "heterog": 1.0}
        disp = low.upper() if low in ("mcar", "mar", "mnar") else low.title()
        return disp, order.get(low, 9.0)
    if fname == "Imbalance":
        imap = {
            "bal": ("Balanced", 0.0),
            "balanced": ("Balanced", 0.0),
            "unbal": ("Unbalanced", 1.0),
            "logn": ("Lognormal", 2.0),
            "giants": ("Giant Clusters", 3.0),
        }
        return imap.get(low, (rv.title(), 5.0))
    if "p" in low or "_" in low:
        num_s = low.replace("p", ".").replace("_", ".")
        try:
            v = float(num_s)
            return f"{fname}={v:g}", v
        except ValueError:
            return f"{fname}={rv}", 0.0
    try:
        iv = int(rv)
    except ValueError:
        return f"{fname}={rv}", 0.0

    if fname in ("G", "K", "N", "T", "PSU/Stratum"):
        return f"{fname}={iv}", float(iv)
    if fname == "Miss":
        return f"Miss={iv}%", float(iv)
    if fname == "Rel":
        return f"Rel=0.{iv:02d}", float(iv) / 100.0
    if fname in ("ICC", "ICS"):
        if iv == 0:
            return f"{fname}=0", 0.0
        v = iv / 100.0 if len(rv) == 2 else float(iv)
        return f"{fname}={v:g}", v
    if fname == "CV":
        if iv == 0:
            return "CV=0", 0.0
        v = (iv / 10.0) if len(rv) == 2 else float(iv)
        return f"CV={v:g}", v
    if fname == "Omit":
        if iv == 0:
            return "Omit=0", 0.0
        v = 1.0 if iv == 100 else (iv / 100.0 if len(rv) >= 2 else float(iv))
        return f"Omit={v:g}", v
    return f"{fname}={iv}", float(iv)


def parse_factorial_scenario_axes(
    scenario_keys: Sequence[str],
) -> dict[str, Any]:
    """Parse scenario IDs into varying factorial axes `(x_factor, panel_factors)` when structured."""
    parsed_per_scen: dict[str, dict[str, tuple[str, float]]] = {}
    factor_levels: dict[str, set[str]] = {}

    for sk in scenario_keys:
        s_map: dict[str, tuple[str, float]] = {}
        for fname, pat in _FACTOR_PATTERNS:
            m = pat.search(sk)
            if m:
                disp, num = _decode_factor_value(fname, m.group(1))
                s_map[fname] = (disp, num)
                factor_levels.setdefault(fname, set()).add(disp)
        parsed_per_scen[sk] = s_map

    # Keep factors that appear in >= 80% of scenarios and have >= 2 distinct levels
    min_cov = max(2, math.ceil(0.80 * len(scenario_keys)))
    varying_factors = [
        fname
        for fname, levels in factor_levels.items()
        if len(levels) >= 2 and sum(1 for sk in scenario_keys if fname in parsed_per_scen[sk]) >= min_cov
    ]

    if len(varying_factors) < 2:
        return {"structured": False, "varying_factors": varying_factors, "parsed": parsed_per_scen}

    # Prefer continuous/ordered progression factors on horizontal x-axis (`2..6` levels)
    x_priority = ("Sel", "Tau", "Rho", "Omit", "Miss", "ICS", "CV", "ICC", "G", "K", "N", "T", "PSU/Stratum", "AR", "Rel", "Imbalance", "Mechanism")
    x_candidates = [f for f in x_priority if f in varying_factors and 2 <= len(factor_levels[f]) <= 6]
    if not x_candidates:
        x_candidates = sorted(varying_factors, key=lambda f: len(factor_levels[f]), reverse=True)
    x_factor = x_candidates[0]
    panel_factors = [f for f in varying_factors if f != x_factor]

    # Build panel assignment for each scenario
    panels: dict[str, list[tuple[float, str, str]]] = {}
    panel_sort: dict[str, tuple[float, ...]] = {}
    for idx, sk in enumerate(scenario_keys):
        sm = parsed_per_scen[sk]
        p_parts = [sm[pf][0] for pf in panel_factors if pf in sm]
        p_nums = tuple(sm[pf][1] for pf in panel_factors if pf in sm)
        p_title = " | ".join(p_parts) if p_parts else "Baseline Stratum"
        x_disp, x_num = sm.get(x_factor, (sk, float(idx)))
        # Remove redundant `Factor=` prefix on x tick label when axis label already names `x_factor`
        short_x = x_disp.split("=", 1)[1] if ("=" in x_disp and len(factor_levels[x_factor]) >= 3) else x_disp
        panels.setdefault(p_title, []).append((x_num, short_x, sk))
        panel_sort.setdefault(p_title, p_nums)

    # Verify panels don't collapse multiple distinct scenarios onto identical (panel, x_label) unless <= 12 panels
    has_collision = any(
        len({item[1] for item in items}) < len(items)
        for items in panels.values()
    )
    if has_collision or len(panels) > 12 or len(panels) < 2:
        return {"structured": False, "varying_factors": varying_factors, "parsed": parsed_per_scen}

    ordered_panels = sorted(panels.keys(), key=lambda k: panel_sort.get(k, (0.0,)))
    for pk in ordered_panels:
        panels[pk].sort(key=lambda t: t[0])

    return {
        "structured": True,
        "x_factor": x_factor,
        "panel_factors": panel_factors,
        "ordered_panels": ordered_panels,
        "panels": panels,
    }


def _compute_grid_dims(n_panels: int) -> tuple[int, int]:
    if n_panels <= 3:
        return 1, n_panels
    if n_panels == 4:
        return 2, 2
    if n_panels <= 6:
        return 2, 3
    if n_panels <= 9:
        return 3, 3
    return 3, 4


def render_faceted_simulation_grid(
    results_obj: Mapping[str, Any],
    candidate_dir: str | Path,
    *,
    metric: str = "coverage_and_rmse",
    out_filename: str = "sim_fig1_performance.pdf",
    nominal_coverage: float = 0.95,
) -> dict[str, Any]:
    """Render 100% of `results_obj['simulation_cells']` without `[:10]` truncation or label overlap.

    - When `parse_factorial_scenario_axes` detects `>= 2` crossed factors (`2..12` panels), renders
      a publication-grade 2D small-multiples lattice (`figures/<out_filename>`).
    - Otherwise renders a clean two-column horizontal Cleveland dot-and-whisker grid over ALL
      scenarios (`y`-axis horizontal labels -> zero rotated x-tick collisions).
    """
    cdir = Path(candidate_dir)
    fig_dir = cdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_p = fig_dir / out_filename

    sim_cells = results_obj.get("simulation_cells") if isinstance(results_obj.get("simulation_cells"), Mapping) else {}
    if not sim_cells:
        raise ValueError("results_obj['simulation_cells'] is empty; cannot render faceted simulation grid.")

    dgp_labels = results_obj.get("dgp_labels") if isinstance(results_obj.get("dgp_labels"), Mapping) else {}
    arm_disp_map = results_obj.get("arm_display_labels") if isinstance(results_obj.get("arm_display_labels"), Mapping) else {}
    dgp_disp_map = results_obj.get("dgp_display_labels") if isinstance(results_obj.get("dgp_display_labels"), Mapping) else {}

    scen_keys = list(sim_cells.keys())
    first_arm_map = sim_cells[scen_keys[0]]
    arms = (
        [str(m) for m in results_obj["methods"]]
        if isinstance(results_obj.get("methods"), Sequence) and not isinstance(results_obj.get("methods"), str)
        else (list(first_arm_map.keys()) if isinstance(first_arm_map, Mapping) else [])
    )
    r_exec = max(int(results_obj.get("replications_executed") or 1900), 10)
    nom_mcse = math.sqrt(nominal_coverage * (1.0 - nominal_coverage) / r_exec)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
        }
    )

    arm_short_labels = [_humanize_plot_text(a, arm_disp_map, mode="short") for a in arms]
    parsed = parse_factorial_scenario_axes(scen_keys)

    all_covs = [
        float(((sim_cells[sk] or {}).get(a) or {}).get("coverage", float("nan")))
        for sk in scen_keys
        for a in arms
    ]
    finite_covs = [c for c in all_covs if math.isfinite(c)]
    cov_ymin = max(0.0, min(0.84, min(finite_covs) - 0.035)) if (finite_covs and min(finite_covs) >= 0.45) else -0.02

    if parsed["structured"] and metric in ("coverage", "rmse", "coverage_and_rmse"):
        ordered_panels: list[str] = parsed["ordered_panels"]
        panels_map: dict[str, list[tuple[float, str, str]]] = parsed["panels"]
        x_factor: str = parsed["x_factor"]
        n_panels = len(ordered_panels)
        nrows, ncols = _compute_grid_dims(n_panels)

        # Build primary metric faceted grid (if coverage_and_rmse, stack Coverage lattice + RMSE lattice or render primary metric)
        primary_m = "coverage" if metric == "coverage" else ("rmse" if metric == "rmse" else "coverage")
        fig_w = max(7.4, 3.1 * ncols)
        fig_h = max(3.6, 2.55 * nrows + 0.85)
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False, sharey=True)

        handles_for_legend: list[Any] = []
        labels_for_legend: list[str] = []

        for p_idx, p_title in enumerate(ordered_panels):
            r_i, c_i = divmod(p_idx, ncols)
            ax = axes[r_i][c_i]
            items = panels_map[p_title]
            xs = np.arange(len(items), dtype=float)
            x_lbls = [it[1] for it in items]
            s_ids = [it[2] for it in items]

            if primary_m == "coverage":
                ax.axhspan(
                    nominal_coverage - 1.96 * nom_mcse,
                    min(1.0, nominal_coverage + 1.96 * nom_mcse),
                    color="#CCCCCC",
                    alpha=0.35,
                    zorder=0,
                )
                ax.axhline(nominal_coverage, color="#222222", linestyle="--", linewidth=0.9, zorder=1)
                ax.set_ylim(cov_ymin, 1.008)

            offs = np.linspace(-0.14, 0.14, max(len(arms), 2)) if len(arms) > 1 else [0.0]
            for a_idx, arm_id in enumerate(arms):
                ys = [
                    float(((sim_cells[sid] or {}).get(arm_id) or {}).get(primary_m, float("nan")))
                    for sid in s_ids
                ]
                errs = [
                    1.96 * float(((sim_cells[sid] or {}).get(arm_id) or {}).get(f"{primary_m}_mcse", 0.0))
                    for sid in s_ids
                ]
                line_container = ax.errorbar(
                    xs + offs[a_idx],
                    ys,
                    yerr=errs,
                    marker=MARKERS[a_idx % len(MARKERS)],
                    color=OKABE_ITO_PALETTE[a_idx % len(OKABE_ITO_PALETTE)],
                    linewidth=1.35,
                    markersize=4.8,
                    capsize=2.0,
                    label=arm_short_labels[a_idx],
                )
                if p_idx == 0:
                    handles_for_legend.append(line_container)
                    labels_for_legend.append(arm_short_labels[a_idx])

            ax.set_title(p_title, fontsize=8.8, pad=4)
            ax.set_xticks(xs)
            # Short horizontal tick labels (`0`, `0.25`, `0.5`, `10%`, `30%`, `50%`) -- ZERO rotation needed!
            rot = 0 if max((len(s) for s in x_lbls), default=0) <= 9 else 14
            ax.set_xticklabels(x_lbls, rotation=rot, ha="center" if rot == 0 else "right", fontsize=8.0)
            if r_i == nrows - 1:
                ax.set_xlabel(f"Factor: {x_factor}", fontsize=8.5)
            if c_i == 0:
                ax.set_ylabel(
                    f"Empirical {round(nominal_coverage * 100)}% Coverage"
                    if primary_m == "coverage"
                    else "RMSE",
                    fontsize=8.8,
                )

        # Hide unused trailing panels cleanly
        for empty_idx in range(n_panels, nrows * ncols):
            r_i, c_i = divmod(empty_idx, ncols)
            axes[r_i][c_i].set_visible(False)

        title_metric = f"Empirical {round(nominal_coverage * 100)}% Coverage" if primary_m == "coverage" else "Root Mean Squared Error (RMSE)"
        fig.suptitle(
            f"Faceted {title_metric} Across All {len(scen_keys)} Factorial Scenarios (R = {r_exec:,})",
            fontsize=10.2,
            y=0.985,
        )
        if handles_for_legend:
            fig.legend(
                handles_for_legend,
                labels_for_legend,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.935),
                ncol=min(len(arms), 4),
                frameon=False,
                fontsize=8.3,
            )
        fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.885))
        fig.savefig(out_p, format="pdf")
        plt.close(fig)
        layout_kind = f"faceted_2d_{nrows}x{ncols}"
    else:
        # Clean two-panel horizontal Cleveland dot-and-whisker layout across ALL scenarios (0 rotated x labels!)
        n_sc = len(scen_keys)
        fig_h = max(4.2, 0.30 * n_sc + 1.3)
        fig, (ax_cov, ax_rmse) = plt.subplots(1, 2, figsize=(11.2, fig_h), sharey=True)
        ys_pos = np.arange(n_sc, dtype=float)
        y_lbls = [
            _humanize_plot_text(
                str(sk) if str(sk) in dgp_disp_map else str(dgp_labels.get(sk) or sk),
                dgp_disp_map,
                mode="short",
                max_short_len=54,
            )
            for sk in scen_keys
        ]
        ax_cov.axvspan(
            nominal_coverage - 1.96 * nom_mcse,
            min(1.0, nominal_coverage + 1.96 * nom_mcse),
            color="#CCCCCC",
            alpha=0.35,
            zorder=0,
        )
        ax_cov.axvline(nominal_coverage, color="#222222", linestyle="--", linewidth=0.9, zorder=1)
        ax_cov.set_xlim(cov_ymin, 1.008)

        offs = np.linspace(-0.18, 0.18, max(len(arms), 2)) if len(arms) > 1 else [0.0]
        handles_for_legend = []
        for a_idx, arm_id in enumerate(arms):
            covs = [float(((sim_cells[sk] or {}).get(arm_id) or {}).get("coverage", float("nan"))) for sk in scen_keys]
            cerrs = [1.96 * float(((sim_cells[sk] or {}).get(arm_id) or {}).get("coverage_mcse", 0.0)) for sk in scen_keys]
            rmses = [float(((sim_cells[sk] or {}).get(arm_id) or {}).get("rmse", float("nan"))) for sk in scen_keys]
            rerrs = [1.96 * float(((sim_cells[sk] or {}).get(arm_id) or {}).get("rmse_mcse", 0.0)) for sk in scen_keys]

            h = ax_cov.errorbar(
                covs,
                ys_pos + offs[a_idx],
                xerr=cerrs,
                fmt=MARKERS[a_idx % len(MARKERS)],
                color=OKABE_ITO_PALETTE[a_idx % len(OKABE_ITO_PALETTE)],
                markersize=4.8,
                linewidth=1.1,
                capsize=1.8,
                label=arm_short_labels[a_idx],
            )
            ax_rmse.errorbar(
                rmses,
                ys_pos + offs[a_idx],
                xerr=rerrs,
                fmt=MARKERS[a_idx % len(MARKERS)],
                color=OKABE_ITO_PALETTE[a_idx % len(OKABE_ITO_PALETTE)],
                markersize=4.8,
                linewidth=1.1,
                capsize=1.8,
            )
            handles_for_legend.append(h)

        ax_cov.set_yticks(ys_pos)
        ax_cov.set_yticklabels(y_lbls, fontsize=8.0)
        ax_cov.invert_yaxis()
        ax_cov.set_xlabel(f"Empirical {round(nominal_coverage * 100)}% Coverage")
        ax_cov.set_title("Coverage (+/- 1.96 MCSE)", fontsize=9.2)
        ax_rmse.set_xlabel("Root Mean Squared Error (RMSE)")
        ax_rmse.set_title("RMSE (+/- 1.96 MCSE)", fontsize=9.2)

        fig.suptitle(
            f"Complete Factorial Performance Profile Across All {n_sc} Scenarios (R = {r_exec:,})",
            fontsize=10.2,
            y=0.985,
        )
        fig.legend(
            handles_for_legend,
            arm_short_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=min(len(arms), 4),
            frameon=False,
            fontsize=8.3,
        )
        fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.90))
        fig.savefig(out_p, format="pdf")
        plt.close(fig)
        layout_kind = "horizontal_cleveland_full_grid"

    return {
        "figure_path": str(out_p),
        "layout_kind": layout_kind,
        "n_scenarios_total": len(scen_keys),
        "n_scenarios_plotted": len(scen_keys),
        "n_arms": len(arms),
    }


@dataclass(frozen=True)
class VisualGeometryFinding:
    code: str
    severity: str  # "error" | "warning"
    page: int
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisualGeometryReport:
    pdf_path: str
    passed: bool
    n_pages_checked: int
    n_spans_checked: int
    findings: list[VisualGeometryFinding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "v11-pdf-visual-geometry/1",
            "pdf_path": self.pdf_path,
            "passed": self.passed,
            "n_pages_checked": self.n_pages_checked,
            "n_spans_checked": self.n_spans_checked,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "findings": [f.to_dict() for f in self.findings],
        }


def _shrunk_core_bbox(bbox: tuple[float, float, float, float], shrink: float = 0.18) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    dx = (x1 - x0) * shrink
    dy = (y1 - y0) * shrink
    return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


def _boxes_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def audit_pdf_visual_geometry(
    pdf_path: str | Path,
    *,
    plotted_scenarios: int | None = None,
    total_scenarios: int | None = None,
    caption_text: str = "",
) -> VisualGeometryReport:
    """Inspect a vector figure PDF via `PyMuPDF` (`fitz`) at `$0.00` API cost for overlapping
    labels, page-margin clipping, raw identifier leaks, and caption-vs-plotted scenario mismatches.
    """
    import pymupdf as fitz

    p = Path(pdf_path)
    findings: list[VisualGeometryFinding] = []
    if not p.is_file():
        return VisualGeometryReport(
            pdf_path=str(p),
            passed=False,
            n_pages_checked=0,
            n_spans_checked=0,
            findings=[
                VisualGeometryFinding(
                    code="FIGURE_PDF_MISSING",
                    severity="error",
                    page=0,
                    message=f"Figure PDF does not exist: {p}",
                )
            ],
        )

    doc = fitz.open(str(p))
    n_pages = len(doc)
    total_spans = 0
    try:
        for p_idx, page in enumerate(doc, start=1):
            pw = float(page.rect.width)
            ph = float(page.rect.height)
            td = page.get_text("dict")
            spans: list[tuple[str, tuple[float, float, float, float]]] = []
            for blk in td.get("blocks") or []:
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines") or []:
                    # Merge spans on the exact same line when contiguous, or check per-line bbox
                    line_txt = "".join(str(sp.get("text") or "") for sp in (ln.get("spans") or [])).strip()
                    lb = ln.get("bbox")
                    if not line_txt or not lb or len(line_txt) <= 1:
                        continue
                    bbox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
                    if (bbox[2] - bbox[0]) < 2.0 or (bbox[3] - bbox[1]) < 2.0:
                        continue
                    spans.append((line_txt, bbox))
                    total_spans += 1

                    # 1. Page-edge clipping check (tolerance 2.0 pt)
                    if bbox[0] < -2.0 or bbox[1] < -2.0 or bbox[2] > pw + 2.0 or bbox[3] > ph + 2.0:
                        findings.append(
                            VisualGeometryFinding(
                                code="TEXT_CLIPPED_AT_PAGE_EDGE",
                                severity="error",
                                page=p_idx,
                                message=f"Text '{line_txt[:40]}' extends outside page bounds ({pw:.1f}x{ph:.1f}pt).",
                                details={"text": line_txt, "bbox": list(bbox)},
                            )
                        )

                    # 2. Raw snake_case / parameter token leak check
                    m_leak = _RAW_CODE_LEAK_RE.search(line_txt)
                    if m_leak:
                        findings.append(
                            VisualGeometryFinding(
                                code="RAW_CODE_IN_FIGURE_TEXT",
                                severity="error",
                                page=p_idx,
                                message=f"Figure contains raw identifier token '{m_leak.group(0)}' in '{line_txt[:50]}'.",
                                details={"token": m_leak.group(0), "text": line_txt},
                            )
                        )

            # 3. Pairwise text-box collision check (core 64% boxes overlapping >= 22% of smaller box area)
            for i in range(len(spans)):
                txt_a, box_a = spans[i]
                core_a = _shrunk_core_bbox(box_a, shrink=0.18)
                area_a = max((core_a[2] - core_a[0]) * (core_a[3] - core_a[1]), 1e-6)
                for j in range(i + 1, len(spans)):
                    txt_b, box_b = spans[j]
                    core_b = _shrunk_core_bbox(box_b, shrink=0.18)
                    ov = _boxes_overlap_area(core_a, core_b)
                    if ov <= 0.0:
                        continue
                    area_b = max((core_b[2] - core_b[0]) * (core_b[3] - core_b[1]), 1e-6)
                    ratio = ov / min(area_a, area_b)
                    if ratio >= 0.22:
                        findings.append(
                            VisualGeometryFinding(
                                code="TEXT_BBOX_OVERLAP",
                                severity="error",
                                page=p_idx,
                                message=f"Colliding figure labels '{txt_a[:30]}' and '{txt_b[:30]}' (overlap={ratio:.2f}).",
                                details={"text_a": txt_a, "text_b": txt_b, "overlap_ratio": round(ratio, 3)},
                            )
                        )
    finally:
        doc.close()

    # 4. Caption-vs-plotted scenario coverage check (catches "across all evaluated scenarios" on [:10] subset)
    if (
        plotted_scenarios is not None
        and total_scenarios is not None
        and plotted_scenarios < total_scenarios
        and caption_text
        and re.search(r"\b(?:all\s+(?:\d+\s+)?(?:evaluated|preregistered|factorial)?\s*scenarios|across\s+evaluated\s+simulation\s+scenarios)\b", caption_text, re.IGNORECASE)
    ):
        findings.append(
            VisualGeometryFinding(
                code="CAPTION_SCENARIO_COUNT_OVERCLAIM",
                severity="error",
                page=1,
                message=(
                    f"Caption claims coverage across all evaluated scenarios, but figure plots only "
                    f"{plotted_scenarios} of {total_scenarios} scenarios."
                ),
                details={"plotted_scenarios": plotted_scenarios, "total_scenarios": total_scenarios},
            )
        )

    return VisualGeometryReport(
        pdf_path=str(p),
        passed=(sum(1 for f in findings if f.severity == "error") == 0),
        n_pages_checked=n_pages,
        n_spans_checked=total_spans,
        findings=findings,
    )
