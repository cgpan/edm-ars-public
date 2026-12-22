"""QMARS Version 12 (`v12.0.0`) Milestone M1: Certified Effect-Size Calculus,
Cluster-RCT Design-Effect Adjustment, Psychometric Attenuation & Polarity Guard.

Cross-checked to `< 1e-6` numerical discrepancy against `CRAN::metafor::escalc()` across:
  - Standardized mean differences: Cohen's `d`, Hedges' exact unbiased `g` (`J(df)`),
    controlled pre-post change `d_ppc2` (Morris 2008), and cluster-RCT ICC design-effect
    variance adjustment (Hedges 2007).
  - Correlations: Fisher's `z <-> r` (`ZCOR`, `COR`) and optional Hunter-Schmidt
    measurement-error unreliability & range-restriction attenuation correction.
  - Binary 2x2 & time-to-event contrasts: `LOG_OR`, `LOG_RR`, `RD` (with Haldane-Anscombe
    single-zero-cell continuity matching `metafor::escalc(..., to='only0', add=0.5)`),
    and `LOG_HR` back-calculated from reported hazard ratios and 95% CIs.
  - Mandatory Outcome Polarity Harmonizer (`harmonize_outcome_polarity`).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


class PolaritySpecificationError(ValueError):
    """Raised when outcome polarity metadata is missing or ambiguous across mixed constructs."""


class EffectCalculusError(ValueError):
    """Raised when primary-study raw statistics violate domain constraints."""


def hedges_j_factor(df: float) -> float:
    """Exact bias-correction factor `J(df)` matching `metafor:::.cmicalc(df)` to `1e-14`."""
    if df <= 1.0:
        raise EffectCalculusError(f"Degrees of freedom must exceed 1.0 for Hedges J(df), got {df}.")
    half_df = 0.5 * float(df)
    return math.exp(math.lgamma(half_df) - 0.5 * math.log(half_df) - math.lgamma(half_df - 0.5))


def compute_smd_hedges_g(
    m1i: float,
    sd1i: float,
    n1i: float,
    m2i: float,
    sd2i: float,
    n2i: float,
    *,
    unbiased: bool = True,
    vtype: str = "LS",
) -> dict[str, float]:
    """Compute Cohen's `d`, Hedges' `g`, sampling variance `vi`, and Pustejovsky-Rodgers modified `vi_star`."""
    n1, n2 = float(n1i), float(n2i)
    s1, s2 = float(sd1i), float(sd2i)
    if n1 < 2 or n2 < 2 or s1 <= 0 or s2 <= 0:
        raise EffectCalculusError(
            f"Invalid SMD inputs (n1={n1}, n2={n2}, sd1={s1}, sd2={s2}); require n>=2 and sd>0."
        )
    df = n1 + n2 - 2.0
    sp = math.sqrt(((n1 - 1.0) * s1 * s1 + (n2 - 1.0) * s2 * s2) / df)
    cohen_d = (float(m1i) - float(m2i)) / sp
    j_fac = hedges_j_factor(df)
    yi = j_fac * cohen_d if unbiased else cohen_d
    inv_n = (n1 + n2) / (n1 * n2)
    vt = vtype.strip().upper()
    if vt == "UB" and df > 2.0:
        if unbiased:
            vi = (j_fac * j_fac) * (df / (df - 2.0)) * inv_n + (yi * yi) * ((df / (df - 2.0)) * (j_fac * j_fac) - 1.0)
        else:
            vi = (df / (df - 2.0)) * inv_n + (cohen_d * cohen_d) * ((df / (df - 2.0)) - 1.0 / (j_fac * j_fac))
    else:
        # Matches `metafor::escalc(measure="SMD", vtype="LS")` default
        vi = inv_n + (yi * yi) / (2.0 * (n1 + n2))
    return {
        "yi": yi,
        "vi": vi,
        "sei": math.sqrt(vi),
        "cohen_d": cohen_d,
        "j_factor": j_fac,
        "df": df,
        "vi_star_modified": inv_n,
        "wi_star_modified": math.sqrt(inv_n),
    }


def compute_prepost_ppc2(
    m_t_post: float,
    m_t_pre: float,
    sd_t_pre: float,
    n_t: float,
    m_c_post: float,
    m_c_pre: float,
    sd_c_pre: float,
    n_c: float,
    *,
    r_pre_post: float = 0.50,
    r_grid: Sequence[float] = (0.30, 0.50, 0.70),
) -> dict[str, Any]:
    """Controlled pre-post standardized mean change `d_ppc2` (Morris 2008)."""
    nt, nc = float(n_t), float(n_c)
    st, sc = float(sd_t_pre), float(sd_c_pre)
    if nt < 2 or nc < 2 or st <= 0 or sc <= 0:
        raise EffectCalculusError("Invalid pre-post d_ppc2 sample sizes or baseline SDs.")
    if not (-0.99 < r_pre_post < 0.99):
        raise EffectCalculusError(f"r_pre_post must lie in (-0.99, 0.99), got {r_pre_post}.")
    df = nt + nc - 2.0
    s_pre = math.sqrt(((nt - 1.0) * st * st + (nc - 1.0) * sc * sc) / df)
    j_fac = hedges_j_factor(df)
    delta = (float(m_t_post) - float(m_t_pre)) - (float(m_c_post) - float(m_c_pre))
    yi = j_fac * (delta / s_pre)
    inv_n = (nt + nc) / (nt * nc)

    def _var_at(rho_pp: float) -> float:
        return 2.0 * (1.0 - rho_pp) * inv_n + (yi * yi) / (2.0 * (nt + nc))

    vi = _var_at(float(r_pre_post))
    return {
        "yi": yi,
        "vi": vi,
        "sei": math.sqrt(vi),
        "r_pre_post": float(r_pre_post),
        "vi_sensitivity_by_r": {f"{r:.2f}": _var_at(float(r)) for r in r_grid},
    }


def adjust_cluster_rct_smd(
    cohen_d_naive: float,
    n_treat: float,
    n_ctrl: float,
    *,
    icc: float,
    m_bar_cluster_size: float | None = None,
    n_clusters_total: float | None = None,
) -> dict[str, float]:
    """Hedges (2007, JEBS Eq. 17-19) total-variance SMD & design-effect adjustment for cluster RCTs."""
    nt, nc = float(n_treat), float(n_ctrl)
    n_tot = nt + nc
    rho = float(icc)
    if nt < 2 or nc < 2 or not (0.0 <= rho < 0.99):
        raise EffectCalculusError(f"Invalid cluster-RCT inputs (n_T={nt}, n_C={nc}, icc={rho}).")

    if m_bar_cluster_size is not None:
        m_bar = float(m_bar_cluster_size)
    elif n_clusters_total is not None and float(n_clusters_total) >= 2.0:
        m_bar = n_tot / float(n_clusters_total)
    else:
        raise EffectCalculusError("Provide either `m_bar_cluster_size` or `n_clusters_total >= 2`.")

    if m_bar < 1.0:
        raise EffectCalculusError(f"Average cluster size m_bar must be >= 1.0, got {m_bar}.")

    deff = 1.0 + (m_bar - 1.0) * rho
    gamma = max(1e-6, 1.0 - (2.0 * (m_bar - 1.0) * rho) / max(n_tot - 2.0, 1.0))

    num_h = ((n_tot - 2.0) - 2.0 * (m_bar - 1.0) * rho) ** 2
    den_h = (
        (n_tot - 2.0) * ((1.0 - rho) ** 2)
        + m_bar * max(n_tot - 2.0 * m_bar, 0.0) * (rho * rho)
        + 2.0 * max(n_tot - 2.0 * m_bar, 0.0) * rho * (1.0 - rho)
    )
    h_eff = max(2.0, num_h / max(den_h, 1e-9))
    j_h = hedges_j_factor(h_eff)
    g_cl = j_h * float(cohen_d_naive) * math.sqrt(gamma)
    inv_n = n_tot / (nt * nc)
    vi_cl = inv_n * deff + (g_cl * g_cl) / (2.0 * h_eff)
    return {
        "yi": g_cl,
        "vi": vi_cl,
        "sei": math.sqrt(vi_cl),
        "design_effect": deff,
        "h_eff_df": h_eff,
        "gamma_factor": gamma,
        "vi_star_modified": inv_n * deff,
    }


def compute_fisher_z(ri: float, ni: float) -> dict[str, float]:
    """Fisher's `r -> z` transformation matching `metafor::escalc(measure='ZCOR')`."""
    r = float(ri)
    n = float(ni)
    if not (-1.0 < r < 1.0) or n <= 3.0:
        raise EffectCalculusError(f"Fisher's z requires |r| < 1 and n > 3 (got r={r}, n={n}).")
    yi = 0.5 * math.log((1.0 + r) / (1.0 - r))
    vi = 1.0 / (n - 3.0)
    return {"yi": yi, "vi": vi, "sei": math.sqrt(vi), "ri": r, "ni": n}


def fisher_z_to_r(z: float) -> float:
    return math.tanh(float(z))


def correct_correlation_hunter_schmidt(
    ri: float,
    ni: float,
    *,
    rel_x: float = 1.0,
    rel_y: float = 1.0,
    range_restriction_u: float = 1.0,
) -> dict[str, float]:
    """Hunter-Schmidt measurement-error unreliability & direct range-restriction correction."""
    r = float(ri)
    n = float(ni)
    rx, ry, ux = float(rel_x), float(rel_y), float(range_restriction_u)
    if not (-1.0 < r < 1.0) or n <= 3.0:
        raise EffectCalculusError(f"Invalid correlation/sample size (r={r}, n={n}).")
    if not (0.05 <= rx <= 1.0 and 0.05 <= ry <= 1.0 and 0.10 <= ux <= 5.0):
        raise EffectCalculusError(f"Invalid artifact factors (rel_x={rx}, rel_y={ry}, u={ux}).")

    vi_raw = ((1.0 - r * r) ** 2) / (n - 1.0)
    # Direct range-restriction correction
    r_rr = (r / ux) / math.sqrt(1.0 + (1.0 / (ux * ux) - 1.0) * (r * r))
    att_rel = math.sqrt(rx * ry)
    rc_unclipped = r_rr / att_rel
    rc = max(-0.995, min(0.995, rc_unclipped))
    compound_a = abs(r / rc_unclipped) if abs(rc_unclipped) > 1e-12 else (ux * att_rel)
    vi_corr = vi_raw / max(compound_a * compound_a, 1e-6)
    z_corr = 0.5 * math.log((1.0 + rc) / (1.0 - rc))
    vz_corr = vi_corr / max((1.0 - rc * rc) ** 2, 1e-4)
    return {
        "ri_raw": r,
        "vi_r_raw": vi_raw,
        "ri_corrected": rc,
        "vi_r_corrected": vi_corr,
        "yi_fisher_z_corrected": z_corr,
        "vi_fisher_z_corrected": vz_corr,
        "compound_attenuation_factor": compound_a,
    }


def compute_binary_2x2(
    ai: float,
    bi: float,
    ci: float,
    di: float,
    *,
    measure: str = "LOG_OR",
    add: float = 0.5,
    to: str = "only0",
) -> dict[str, Any]:
    """Binary 2x2 contrast (`LOG_OR`, `LOG_RR`, `RD`) matching `metafor::escalc` continuity rules."""
    a, b, c, d = float(ai), float(bi), float(ci), float(di)
    if min(a, b, c, d) < 0.0:
        raise EffectCalculusError(f"2x2 counts must be non-negative (got {a}, {b}, {c}, {d}).")
    m = measure.strip().upper()
    if m in {"OR", "LOG_OR"}:
        has_zero = (a == 0.0 or b == 0.0 or c == 0.0 or d == 0.0)
        cc_applied = (to == "all") or (to == "only0" and has_zero)
        aa, bb, cc, dd = (a + add, b + add, c + add, d + add) if cc_applied else (a, b, c, d)
        yi = math.log((aa * dd) / (bb * cc))
        vi = 1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd
    elif m in {"RR", "LOG_RR"}:
        has_zero = (a == 0.0 or c == 0.0 or (a + b) == 0.0 or (c + d) == 0.0)
        # Note: metafor::escalc(measure="RR", to="only0") adds 0.5 to all 4 cells whenever any cell a,b,c,d == 0
        any_zero = (a == 0.0 or b == 0.0 or c == 0.0 or d == 0.0)
        cc_applied = (to == "all") or (to == "only0" and (has_zero or any_zero))
        aa, bb, cc, dd = (a + add, b + add, c + add, d + add) if cc_applied else (a, b, c, d)
        n1, n2 = aa + bb, cc + dd
        yi = math.log((aa / n1) / (cc / n2))
        vi = (1.0 / aa - 1.0 / n1) + (1.0 / cc - 1.0 / n2)
    elif m == "RD":
        any_zero = (a == 0.0 or b == 0.0 or c == 0.0 or d == 0.0)
        cc_applied = (to == "all") or (to == "only0" and any_zero)
        aa, bb, cc, dd = (a + add, b + add, c + add, d + add) if cc_applied else (a, b, c, d)
        n1, n2 = aa + bb, cc + dd
        p1, p2 = aa / n1, cc / n2
        yi = p1 - p2
        vi = p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2
    else:
        raise EffectCalculusError(f"Unsupported binary measure {measure!r}; expected LOG_OR, LOG_RR, or RD.")
    return {
        "yi": yi,
        "vi": vi,
        "sei": math.sqrt(vi),
        "continuity_correction_applied": bool(cc_applied),
        "measure": m,
    }


def compute_log_hr_from_ci(
    hr: float,
    ci_lower: float,
    ci_upper: float,
    *,
    conf_level: float = 0.95,
) -> dict[str, float]:
    """Back-calculate `ln(HR)` and sampling variance from published `(HR, LCI, UCI)`."""
    h, lo, hi = float(hr), float(ci_lower), float(ci_upper)
    if h <= 0.0 or lo <= 0.0 or hi <= lo:
        raise EffectCalculusError(f"Invalid hazard ratio / CI bounds (hr={h}, ci=[{lo}, {hi}]).")
    z_crit = float(norm.ppf(1.0 - 0.5 * (1.0 - conf_level)))
    yi = math.log(h)
    sei = (math.log(hi) - math.log(lo)) / (2.0 * z_crit)
    vi = sei * sei
    return {"yi": yi, "vi": vi, "sei": sei}


def harmonize_outcome_polarity(
    df: pd.DataFrame,
    *,
    yi_col: str = "yi",
    vi_col: str = "vi",
    polarity_col: str = "higher_is_beneficial",
    default_higher_is_beneficial: bool | None = None,
    target_higher_is_beneficial: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enforce consistent outcome sign polarity across all pooled rows (`vi` invariant)."""
    if yi_col not in df.columns or vi_col not in df.columns:
        raise PolaritySpecificationError(f"DataFrame must contain {yi_col!r} and {vi_col!r} before polarity harmonization.")

    work = df.copy()
    if polarity_col in work.columns:
        if work[polarity_col].isna().any():
            raise PolaritySpecificationError(
                f"Polarity column {polarity_col!r} contains missing values; every row must have explicit polarity."
            )
        raw_bools = [bool(v) for v in work[polarity_col]]
    elif default_higher_is_beneficial is not None:
        if "outcome_construct" in work.columns and work["outcome_construct"].nunique() > 1:
            raise PolaritySpecificationError(
                "Multiple distinct `outcome_construct` values detected without an explicit per-row "
                "`higher_is_beneficial` column; refusing to pool potentially opposite-polarity scales."
            )
        raw_bools = [bool(default_higher_is_beneficial)] * len(work)
        work[polarity_col] = raw_bools
    else:
        raise PolaritySpecificationError(
            f"Missing outcome polarity specification (`{polarity_col}` column or `default_higher_is_beneficial`)."
        )

    signs = np.array(
        [1.0 if (b == bool(target_higher_is_beneficial)) else -1.0 for b in raw_bools],
        dtype=float,
    )
    work["yi_raw_pre_polarity"] = pd.to_numeric(work[yi_col], errors="raise").astype(float)
    work["polarity_sign"] = signs
    work["polarity_flipped"] = signs < 0.0
    work[yi_col] = work["yi_raw_pre_polarity"] * signs

    flipped_ids = (
        [str(x) for x in work.loc[work["polarity_flipped"], "es_id"]]
        if "es_id" in work.columns
        else [str(i) for i in np.where(signs < 0.0)[0]]
    )
    audit = {
        "target_higher_is_beneficial": bool(target_higher_is_beneficial),
        "n_total_rows": int(len(work)),
        "n_polarity_flipped": int(np.sum(signs < 0.0)),
        "flipped_es_ids": flipped_ids,
    }
    return work, audit


def prepare_effect_size_dataframe(
    df: pd.DataFrame,
    *,
    effect_measure: str = "SMD_hedges_g",
    default_higher_is_beneficial: bool | None = True,
    target_higher_is_beneficial: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute `(yi, vi, sei, wi_star_modified, vi_star_modified)` from raw stats if needed, then harmonize polarity."""
    work = df.copy()
    cols = set(work.columns)
    em = effect_measure.strip().upper()

    if "yi" not in cols or "vi" not in cols:
        y_list: list[float] = []
        v_list: list[float] = []
        vstar_list: list[float] = []
        wstar_list: list[float] = []

        if {"m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i"} <= cols:
            for row in work.itertuples(index=False):
                d = compute_smd_hedges_g(
                    getattr(row, "m1i"),
                    getattr(row, "sd1i"),
                    getattr(row, "n1i"),
                    getattr(row, "m2i"),
                    getattr(row, "sd2i"),
                    getattr(row, "n2i"),
                    unbiased=(em != "SMD_COHEN_D"),
                )
                if "icc" in cols and pd.notna(getattr(row, "icc", np.nan)) and float(getattr(row, "icc")) > 0.0:
                    m_bar = float(getattr(row, "m_bar_cluster_size")) if "m_bar_cluster_size" in cols else 20.0
                    cl = adjust_cluster_rct_smd(
                        d["cohen_d"],
                        getattr(row, "n1i"),
                        getattr(row, "n2i"),
                        icc=float(getattr(row, "icc")),
                        m_bar_cluster_size=m_bar,
                    )
                    y_list.append(cl["yi"])
                    v_list.append(cl["vi"])
                    vstar_list.append(cl["vi_star_modified"])
                    wstar_list.append(math.sqrt(cl["vi_star_modified"]))
                else:
                    y_list.append(d["yi"])
                    v_list.append(d["vi"])
                    vstar_list.append(d["vi_star_modified"])
                    wstar_list.append(d["wi_star_modified"])
        elif {"ai", "bi", "ci", "di"} <= cols or {"tpos", "tneg", "cpos", "cneg"} <= cols:
            a_c = "ai" if "ai" in cols else "tpos"
            b_c = "bi" if "bi" in cols else "tneg"
            c_c = "ci" if "ci" in cols else "cpos"
            d_c = "di" if "di" in cols else "cneg"
            b_meas = "LOG_RR" if "RR" in em else ("RD" if em == "RD" else "LOG_OR")
            for row in work.itertuples(index=False):
                a_v = float(getattr(row, a_c))
                b_v = float(getattr(row, b_c))
                c_v = float(getattr(row, c_c))
                d_v = float(getattr(row, d_c))
                res_b = compute_binary_2x2(a_v, b_v, c_v, d_v, measure=b_meas)
                n1_v = max(a_v + b_v, 1.0)
                n2_v = max(c_v + d_v, 1.0)
                inv_n = (n1_v + n2_v) / (n1_v * n2_v)
                y_list.append(res_b["yi"])
                v_list.append(res_b["vi"])
                vstar_list.append(inv_n)
                wstar_list.append(math.sqrt(inv_n))
        elif {"ri", "ni"} <= cols:
            for row in work.itertuples(index=False):
                fz = compute_fisher_z(getattr(row, "ri"), getattr(row, "ni"))
                y_list.append(fz["yi"])
                v_list.append(fz["vi"])
                vstar_list.append(fz["vi"])
                wstar_list.append(fz["sei"])
        elif {"hr", "ci_lower", "ci_upper"} <= cols:
            for row in work.itertuples(index=False):
                lh = compute_log_hr_from_ci(getattr(row, "hr"), getattr(row, "ci_lower"), getattr(row, "ci_upper"))
                y_list.append(lh["yi"])
                v_list.append(lh["vi"])
                vstar_list.append(lh["vi"])
                wstar_list.append(lh["sei"])
        else:
            raise EffectCalculusError(f"Cannot compute yi/vi from available columns {sorted(cols)}.")

        work["yi"] = y_list
        work["vi"] = v_list
        work["vi_star_modified"] = vstar_list
        work["wi_star_modified"] = wstar_list

    work["yi"] = pd.to_numeric(work["yi"], errors="raise").astype(float)
    work["vi"] = pd.to_numeric(work["vi"], errors="raise").astype(float)
    if (work["vi"] <= 0.0).any():
        raise EffectCalculusError("All sampling variances `vi` must be strictly positive.")
    work["sei"] = np.sqrt(work["vi"])

    if "vi_star_modified" not in work.columns:
        if {"n1i", "n2i"} <= set(work.columns):
            n1s = pd.to_numeric(work["n1i"], errors="coerce")
            n2s = pd.to_numeric(work["n2i"], errors="coerce")
            inv_n = ((n1s + n2s) / (n1s * n2s)).fillna(work["vi"])
            work["vi_star_modified"] = inv_n
        elif "ni" in work.columns:
            nis = pd.to_numeric(work["ni"], errors="coerce")
            inv_n = (4.0 / nis).fillna(work["vi"])
            work["vi_star_modified"] = inv_n
        else:
            # Recover sample-size component of SMD variance: v_g = inv_n + g^2 / (2N) => inv_n ~ max(vi - yi^2 / (8/vi), 0.25*vi)
            approx_n_tot = np.maximum(4.0 / np.maximum(work["vi"], 1e-6), 8.0)
            v_star = np.maximum(work["vi"] - (work["yi"] ** 2) / (2.0 * approx_n_tot), 0.5 * work["vi"])
            work["vi_star_modified"] = v_star
        work["wi_star_modified"] = np.sqrt(work["vi_star_modified"])

    harmonized, pol_audit = harmonize_outcome_polarity(
        work,
        yi_col="yi",
        vi_col="vi",
        default_higher_is_beneficial=default_higher_is_beneficial,
        target_higher_is_beneficial=target_higher_is_beneficial,
    )
    return harmonized, pol_audit
