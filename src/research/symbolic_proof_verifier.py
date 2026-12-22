"""QMARS Version 11 (`v11.0.0`) Milestone M3: Computer-Algebra (`SymPy`) Symbolic Proof
& Asymptotic Bias Verifier (`$0.00` API spend).

Addresses Post-V10 Bottleneck B3:
  Verifies formal mathematical propositions, closed-form bias expressions, boundary limits,
  and MSE crossover thresholds algebraically via `sympy`, executes optional study-local
  `verify_theory.py` proof scripts, cross-checks qualitative predictions against Monte Carlo
  `results.json` cells, and emits `symbolic_proof_report.json` chained into W3C PROV lineage.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import sympy as sp

from qmars.kernel.contracts import utc_now_iso


@dataclass(frozen=True)
class SymbolicPropositionResult:
    proposition_id: str
    title: str
    domain_tags: tuple[str, ...]
    verified: bool
    symbolic_identities_checked: tuple[str, ...]
    latex_statement: str
    canonical_expr_sha256: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SymbolicTheoryReport:
    run_dir: str
    verified: bool
    n_propositions_checked: int
    n_propositions_verified: int
    propositions: list[SymbolicPropositionResult] = field(default_factory=list)
    custom_script_executed: bool = False
    custom_script_verified: bool = True
    custom_script_output: str = ""
    numerical_alignment_checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "v11-symbolic-proof-report/1",
            "generated_at": utc_now_iso(),
            "run_dir": self.run_dir,
            "verified": self.verified,
            "n_propositions_checked": self.n_propositions_checked,
            "n_propositions_verified": self.n_propositions_verified,
            "custom_script_executed": self.custom_script_executed,
            "custom_script_verified": self.custom_script_verified,
            "custom_script_output": self.custom_script_output,
            "numerical_alignment_checks": list(self.numerical_alignment_checks),
            "propositions": [p.to_dict() for p in self.propositions],
        }


def _expr_sha(exprs: Sequence[sp.Expr]) -> str:
    canonical = " || ".join(sp.srepr(sp.simplify(e)) for e in exprs)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Six Core Computer-Algebra (`SymPy`) Verified Propositions
# ---------------------------------------------------------------------------
def prove_ics_iate_cate_divergence() -> SymbolicPropositionResult:
    """Prove exact divergence between equal-individual `iATE` and equal-cluster `cATE` under ICS."""
    n1, n2 = sp.symbols("n_1 n_2", positive=True)
    tau1, tau2 = sp.symbols("tau_1 tau_2", real=True)

    cate = (tau1 + tau2) / sp.Integer(2)
    iate = (n1 * tau1 + n2 * tau2) / (n1 + n2)
    diff = sp.simplify(iate - cate)
    # Population covariance Cov(n_g, tau_g) / E[n_g] across two equal-probability cluster strata
    e_n = (n1 + n2) / sp.Integer(2)
    cov_n_tau = ((n1 - e_n) * (tau1 - cate) + (n2 - e_n) * (tau2 - cate)) / sp.Integer(2)
    closed_form = sp.simplify(cov_n_tau / e_n)
    factored_form = (n1 - n2) * (tau1 - tau2) / (sp.Integer(2) * (n1 + n2))

    id1_zero = sp.simplify(diff - closed_form) == 0
    id2_zero = sp.simplify(diff - factored_form) == 0
    zero_when_balanced = sp.simplify(diff.subs(n2, n1)) == 0
    zero_when_homog = sp.simplify(diff.subs(tau2, tau1)) == 0

    ok = bool(id1_zero and id2_zero and zero_when_balanced and zero_when_homog)
    return SymbolicPropositionResult(
        proposition_id="ics_iate_cate_divergence",
        title="Informative Cluster Size (ICS) Divergence Between Individual-Average (iATE) and Cluster-Average (cATE) Contrasts",
        domain_tags=("clustered", "ics", "iate", "cate", "multilevel", "jebs", "psychological_methods"),
        verified=ok,
        symbolic_identities_checked=(
            "iATE - cATE == Cov(n_g, tau_g) / E[n_g]",
            "iATE - cATE == (n_1 - n_2)(tau_1 - tau_2) / [2(n_1 + n_2)]",
            "(n_1 == n_2) => (iATE - cATE == 0)",
            "(tau_1 == tau_2) => (iATE - cATE == 0)",
        ),
        latex_statement=(
            r"\tau_{\mathrm{iATE}} - \tau_{\mathrm{cATE}} = \frac{\operatorname{Cov}(n_g, \tau_g)}{\mathbb{E}[n_g]} "
            r"= \frac{(n_1 - n_2)(\tau_1 - \tau_2)}{2(n_1 + n_2)}"
        ),
        canonical_expr_sha256=_expr_sha((diff, closed_form)),
        notes="Proves that equal-cluster estimators diverge from iATE iff both cluster sizes vary and effects covary with cluster size.",
    )


def prove_croon_attenuation_correction() -> SymbolicPropositionResult:
    """Prove classical factor-score attenuation factor and exact bias cancellation under Croon's (2002) correction."""
    psi, theta_e, lam = sp.symbols("psi theta_e lambda", positive=True)
    beta = sp.symbols("beta", real=True)

    var_s = lam**2 * psi + theta_e
    cov_s_y = lam * beta * psi
    beta_naive_scaled = sp.simplify(lam * cov_s_y / var_s)
    attenuation_bias = sp.simplify(beta_naive_scaled - beta)
    expected_bias = -beta * theta_e / (lam**2 * psi + theta_e)

    # Croon correction subtracts measurement-error variance theta_e from Var(S)
    beta_croon = sp.simplify(lam * cov_s_y / (var_s - theta_e))

    id_att = sp.simplify(attenuation_bias - expected_bias) == 0
    id_croon_unbiased = sp.simplify(beta_croon - beta) == 0
    lim_perfect_rel = sp.simplify(sp.limit(beta_naive_scaled, theta_e, 0) - beta) == 0

    ok = bool(id_att and id_croon_unbiased and lim_perfect_rel)
    return SymbolicPropositionResult(
        proposition_id="croon_attenuation_correction",
        title="Measurement-Error Attenuation of Factor-Score Regression and Exact Croon (2002) Bias Cancellation",
        domain_tags=("psychometrika", "plausible_values", "croon", "fsr", "sam", "irt", "measurement_error"),
        verified=ok,
        symbolic_identities_checked=(
            "plim(beta_FSR) - beta == -beta * theta_e / (lambda^2 * psi + theta_e)",
            "plim(beta_Croon) - beta == 0",
            "lim_{theta_e -> 0} plim(beta_FSR) == beta",
        ),
        latex_statement=(
            r"\operatorname{plim}\hat{\beta}_{\mathrm{FSR}} = \frac{\lambda^2 \psi}{\lambda^2 \psi + \theta_e}\beta, \quad "
            r"\operatorname{plim}\hat{\beta}_{\mathrm{Croon}} = \frac{\lambda \operatorname{Cov}(S,Y)}{\operatorname{Var}(S) - \theta_e} = \beta"
        ),
        canonical_expr_sha256=_expr_sha((attenuation_bias, beta_croon)),
        notes="Proves naive factor-score attenuation under finite reliability and exact consistency of Croon variance correction.",
    )


def prove_nickell_ar1_within_bias() -> SymbolicPropositionResult:
    """Prove Nickell's (1981, Eq. 18) exact finite-T dynamic panel bias, T=2 identity -(1+phi)/2, and O(1/T) limit."""
    phi = sp.symbols("phi", real=True)
    sigma2 = sp.symbols("sigma^2", positive=True)
    T_sym = sp.symbols("T", positive=True)

    # 1. Direct stationary covariance derivation for T = 2 within-groups (t = 1, 2):
    gamma0 = sigma2 / (1 - phi**2)
    var_dy = sp.simplify(2 * gamma0 * (1 - phi))
    cov_dy_lag = sp.simplify(2 * gamma0 * phi - gamma0 * (1 + phi**2))
    plim_wg_t2 = sp.simplify(cov_dy_lag / var_dy)
    bias_t2 = sp.simplify(plim_wg_t2 - phi)
    target_t2 = -(1 + phi) / sp.Integer(2)

    # 2. Nickell (1981, Econometrica Eq. 18) exact finite-T formula (with h_T = (1 - phi^T)/(T*(1 - phi))):
    h_T = (1 - phi**T_sym) / (T_sym * (1 - phi))
    nickell_exact = -(1 + phi) / (T_sym - 1) * (1 - h_T) / (1 - (2 * phi / ((1 - phi) * (T_sym - 1))) * (1 - h_T))

    # At T = 2, Nickell's exact formula collapses identically to -(1 + phi) / 2!
    id_t2 = sp.simplify(bias_t2 - target_t2) == 0
    id_nickell_eq18_at_t2 = sp.simplify(nickell_exact.subs(T_sym, 2) - bias_t2) == 0

    # Asymptotic regime |phi| < 1 (so phi^T -> 0 => h_asymp = 1 / (T * (1 - phi))):
    h_asymp = sp.Integer(1) / (T_sym * (1 - phi))
    nickell_asymp = -(1 + phi) / (T_sym - 1) * (1 - h_asymp) / (1 - (2 * phi / ((1 - phi) * (T_sym - 1))) * (1 - h_asymp))
    scaled_limit_ok = sp.simplify(sp.limit((T_sym - 1) * nickell_asymp, T_sym, sp.oo) + (1 + phi)) == 0
    lim_large_t = sp.limit(nickell_asymp, T_sym, sp.oo) == 0

    ok = bool(id_t2 and id_nickell_eq18_at_t2 and scaled_limit_ok and lim_large_t)
    return SymbolicPropositionResult(
        proposition_id="nickell_ar1_within_bias",
        title="Nickell (1981, Eq. 18) Exact Finite-T Dynamic Panel AR(1) Within-Estimator Bias and O(1/T) Decay",
        domain_tags=("mbr", "ema", "ar1", "nickell", "dynamic_panel", "longitudinal", "dsem"),
        verified=ok,
        symbolic_identities_checked=(
            "plim(phi_WG, T=2) - phi == -(1 + phi) / 2",
            "Nickell_Eq18(phi, T=2) == -(1 + phi) / 2",
            "lim_{T -> oo} (T - 1) * Nickell_Eq18(phi, T) == -(1 + phi)",
            "lim_{T -> oo} Nickell_Eq18(phi, T) == 0",
        ),
        latex_statement=(
            r"\operatorname{plim}_{N \to \infty}(\hat{\phi}_{\mathrm{WG}} - \phi)\big|_{T=2} = -\frac{1 + \phi}{2}, \quad "
            r"\lim_{T \to \infty}(T - 1)\operatorname{Bias}_{\mathrm{Nickell}}(\phi, T) = -(1 + \phi)"
        ),
        canonical_expr_sha256=_expr_sha((bias_t2, nickell_asymp)),
        notes="Proves exact Nickell (1981, Eq. 18) finite-T person-mean-centering bias (-(1+phi)/2 at T=2) and -(1+phi)/(T-1) asymptotic rate.",
    )


def prove_informative_weight_variance_crossover() -> SymbolicPropositionResult:
    """Prove exact MSE crossover threshold delta* = sigma * CV(w) / sqrt(n) for informative survey weights."""
    delta = sp.symbols("delta", real=True)
    sigma, cw, n = sp.symbols("sigma c_w n", positive=True)

    mse_unweighted = delta**2 + sigma**2 / n
    # Kish (1965) design effect from weight variability: DEFF_w = 1 + CV(w)^2 = 1 + c_w^2
    mse_weighted = (sigma**2 / n) * (1 + cw**2)
    mse_diff = sp.simplify(mse_unweighted - mse_weighted)
    delta_star = sigma * cw / sp.sqrt(n)

    roots = sp.solve(sp.Eq(mse_diff, 0), delta)
    at_threshold_zero = sp.simplify(mse_diff.subs(delta, delta_star)) == 0
    weighted_wins_above = sp.simplify(mse_diff.subs(delta, 2 * delta_star)) == 3 * sigma**2 * cw**2 / n
    unweighted_wins_at_null = sp.simplify(mse_diff.subs(delta, 0) + sigma**2 * cw**2 / n) == 0
    lim_large_n = sp.limit(delta_star, n, sp.oo) == 0

    ok = bool(len(roots) == 2 and at_threshold_zero and weighted_wins_above and unweighted_wins_at_null and lim_large_n)
    return SymbolicPropositionResult(
        proposition_id="informative_weight_variance_crossover",
        title="Informative Survey-Weight Selection-Bias versus Kish Variance-Inflation MSE Crossover",
        domain_tags=("statistics_in_medicine", "survey", "weights", "informative", "psu", "kish", "dumouchel"),
        verified=ok,
        symbolic_identities_checked=(
            "MSE_unw(delta) - MSE_wt == delta^2 - sigma^2 * c_w^2 / n",
            "MSE_unw(delta*) == MSE_wt at delta* = sigma * c_w / sqrt(n)",
            "MSE_unw(0) < MSE_wt and MSE_unw(2*delta*) > MSE_wt",
            "lim_{n -> oo} delta* == 0",
        ),
        latex_statement=(
            r"\operatorname{MSE}(\hat{\theta}_{\mathrm{unw}}) - \operatorname{MSE}(\hat{\theta}_{\mathrm{wt}}) "
            r"= \delta^2 - \frac{\sigma^2 c_w^2}{n}, \quad \delta^* = \frac{\sigma c_w}{\sqrt{n}}"
        ),
        canonical_expr_sha256=_expr_sha((mse_diff, delta_star)),
        notes="Proves finite-sample efficiency cost of design weights under ignorable sampling (delta=0) and dominance beyond delta*.",
    )


def prove_omitted_variable_cinelli_hazlett_bound() -> SymbolicPropositionResult:
    """Prove exact omitted-confounder bias factorization `gamma * delta_U` and zero-bias Orthogonality."""
    tau, gamma, delta_u = sp.symbols("tau gamma delta_U", real=True)
    var_d = sp.symbols("sigma_D^2", positive=True)

    cov_d_y = tau * var_d + gamma * (delta_u * var_d)
    plim_tau_short = sp.simplify(cov_d_y / var_d)
    ovb = sp.simplify(plim_tau_short - tau)

    id_ovb = sp.simplify(ovb - gamma * delta_u) == 0
    zero_if_no_outcome_link = sp.simplify(ovb.subs(gamma, 0)) == 0
    zero_if_balanced_u = sp.simplify(ovb.subs(delta_u, 0)) == 0

    ok = bool(id_ovb and zero_if_no_outcome_link and zero_if_balanced_u)
    return SymbolicPropositionResult(
        proposition_id="omitted_variable_cinelli_hazlett_bound",
        title="Omitted-Variable Bias Product Factorization and Double-Orthogonality Sufficiency",
        domain_tags=("empirical", "causal", "aera_open", "smr_sociology", "did", "sensitivity", "cinelli"),
        verified=ok,
        symbolic_identities_checked=(
            "plim(tau_short) - tau == gamma * delta_U",
            "(gamma == 0) => (OVB == 0)",
            "(delta_U == 0) => (OVB == 0)",
        ),
        latex_statement=r"\operatorname{plim}\hat{\tau}_{\mathrm{short}} - \tau = \gamma \delta_U",
        canonical_expr_sha256=_expr_sha((ovb,)),
        notes="Underpins omitted-confounder sensitivity bounds (Cinelli & Hazlett, 2020; VanderWeele & Ding, 2017).",
    )


def prove_hierarchical_conformal_exchangeability() -> SymbolicPropositionResult:
    """Prove finite-sample split-conformal coverage bounds `[1 - alpha, 1 - alpha + 1/(m + 1))`."""
    m = sp.symbols("m", integer=True, positive=True)
    alpha = sp.symbols("alpha", positive=True)
    frac = sp.symbols("r", nonnegative=True)  # fractional ceiling slack r = ceil((1-alpha)(m+1)) - (1-alpha)(m+1) in [0, 1)

    q_ceil = (1 - alpha) * (m + 1) + frac
    cov_m = sp.simplify(q_ceil / (m + 1))
    lower_slack = sp.simplify(cov_m - (1 - alpha))
    upper_gap = sp.simplify((1 - alpha + sp.Integer(1) / (m + 1)) - cov_m)

    id_lower = sp.simplify(lower_slack - frac / (m + 1)) == 0
    id_upper = sp.simplify(upper_gap - (1 - frac) / (m + 1)) == 0
    lim_m_inf = sp.limit(cov_m, m, sp.oo) == 1 - alpha

    ok = bool(id_lower and id_upper and lim_m_inf)
    return SymbolicPropositionResult(
        proposition_id="hierarchical_conformal_exchangeability",
        title="Finite-Sample Split-Conformal Coverage Sandwich Bound Under Exchangeable Calibration Ranks",
        domain_tags=("brm", "conformal", "prediction_interval", "coverage", "exchangeability"),
        verified=ok,
        symbolic_identities_checked=(
            "Cov_m - (1 - alpha) == r / (m + 1) >= 0 for r in [0, 1)",
            "[1 - alpha + 1/(m + 1)] - Cov_m == (1 - r) / (m + 1) > 0 for r in [0, 1)",
            "lim_{m -> oo} Cov_m == 1 - alpha",
        ),
        latex_statement=(
            r"1 - \alpha \le \mathbb{P}\!\left(Y_{m+1} \in \hat{C}_{1-\alpha}(X_{m+1})\right) "
            r"= \frac{\lceil (1-\alpha)(m+1) \rceil}{m+1} < 1 - \alpha + \frac{1}{m+1}"
        ),
        canonical_expr_sha256=_expr_sha((cov_m, lower_slack, upper_gap)),
        notes="Proves finite-sample distribution-free marginal coverage bounds and 1/(m+1) upper conservativeness.",
    )


def prove_fair_cate_l2_dual_projection() -> SymbolicPropositionResult:
    """Prove L2(P_W) variational KKT dual fairness projection, nonexpansiveness, and heteroskedastic policy-parity breakdown."""
    # 1. Exact equality-constrained L2 KKT projection: f*_0 = tau - u^T M^{-1} m => E[u f*_0] = m - M(M^{-1} m) = 0
    a, b, d_sym = sp.symbols("a b d", positive=True)
    m1, m2 = sp.symbols("m_1 m_2", real=True)
    M2 = sp.Matrix([[a, b], [b, d_sym]])
    m_vec = sp.Matrix([m1, m2])
    M2_inv = M2.adjugate() / M2.det()
    lam_star = M2_inv * m_vec
    moment_resid = (m_vec - M2 * lam_star).applyfunc(sp.simplify)
    id_orth = moment_resid == sp.zeros(2, 1)

    # 2. Hilbert-space nonexpansiveness: ||d - u^T M^{-1} c||^2 = ||d||^2 - c^T M^{-1} c <= ||d||^2 for PD M2 (a>0, a*d - b^2 > 0)
    c1, c2, norm_d2 = sp.symbols("c_1 c_2 norm_d2", real=True)
    c_vec = sp.Matrix([c1, c2])
    lam_err = M2_inv * c_vec
    proj_err2 = norm_d2 - 2 * (lam_err.T * c_vec)[0] + (lam_err.T * M2 * lam_err)[0]
    quad_reduction = (c_vec.T * M2_inv * c_vec)[0]
    id_nonexp = sp.simplify(proj_err2 - (norm_d2 - quad_reduction)) == 0
    # Complete the square: a * det(M2) * (c^T M2^{-1} c) == (a*c2 - b*c1)^2 + (a*d - b^2)*c1^2 >= 0
    sq_decomp = sp.simplify(
        a * M2.det() * quad_reduction - ((a * c2 - b * c1) ** 2 + (a * d_sym - b**2) * c1**2)
    )
    id_pd_nonneg = sq_decomp == 0

    # 3. Failure of location-family mean-to-policy parity under group heteroskedasticity:
    # For Gaussian scale-location f | S=s ~ N(mu, sigma_s^2) with exact mean parity (mu_1 = mu_0 = mu != 0),
    # P(f > 0 | S=s) = 1/2 * (1 + erf(mu / (sqrt(2) * sigma_s))), whose derivative w.r.t. sigma_s is strictly non-zero when mu != 0.
    mu_c = sp.symbols("mu", positive=True)
    sig = sp.symbols("sigma", positive=True)
    treat_prob = sp.Rational(1, 2) * (sp.Integer(1) + sp.erf(mu_c / (sp.sqrt(2) * sig)))
    d_prob_dsig = sp.simplify(sp.diff(treat_prob, sig))
    expected_deriv = -mu_c * sp.exp(-mu_c**2 / (2 * sig**2)) / (sp.sqrt(2 * sp.pi) * sig**2)
    id_policy_breakdown = sp.simplify(d_prob_dsig - expected_deriv) == 0

    ok = bool(id_orth and id_nonexp and id_pd_nonneg and id_policy_breakdown)
    return SymbolicPropositionResult(
        proposition_id="fair_cate_l2_dual_projection",
        title="Variational L2(P_W) Dual Fairness Projection, Nonexpansiveness, and Heteroskedastic Policy-Parity Breakdown",
        domain_tags=("fairness", "cate", "multilevel", "policy", "projection", "jebs"),
        verified=ok,
        symbolic_identities_checked=(
            "E[u (tau - u^T M^{-1} m)] == 0",
            "||d - u^T M^{-1} c||_L2^2 == ||d||_L2^2 - c^T M^{-1} c",
            "a * det(M) * (c^T M^{-1} c) == (a*c_2 - b*c_1)^2 + (a*d - b^2)*c_1^2 >= 0",
            "d/d(sigma) P(N(mu, sigma^2) > 0) == -mu * exp(-mu^2 / (2*sigma^2)) / (sqrt(2*pi) * sigma^2) != 0",
        ),
        latex_statement=(
            r"f^*_\delta(w) = \tau(w) - \sum_{k=1}^K \lambda_k^* u_k(w), \quad "
            r"\|\hat{f} - f^*_0\|_{L_2}^2 = \|\hat{\tau} - \tau\|_{L_2}^2 - c^\top M^{-1}c \le \|\hat{\tau} - \tau\|_{L_2}^2, \quad "
            r"\frac{\partial}{\partial \sigma}\Pr\{\mathcal{N}(\mu,\sigma^2)>0\} = -\frac{\mu}{\sqrt{2\pi}\sigma^2}e^{-\mu^2/(2\sigma^2)}"
        ),
        canonical_expr_sha256=_expr_sha((proj_err2, quad_reduction, d_prob_dsig)),
        notes="Proves exact KKT L2 dual fairness projection, projection nonexpansiveness, and failure of mean-CATE parity to imply policy parity under heteroskedasticity.",
    )


def prove_smd_variance_artifactual_egger_covariance() -> SymbolicPropositionResult:
    """Prove artifactual non-zero Cov(d, v_d(d)) under null publication selection and exact zero covariance of modified v_d*."""
    n1, n2 = sp.symbols("n_1 n_2", positive=True)
    delta = sp.symbols("delta", real=True)
    eps = sp.symbols("varepsilon", real=True)

    inv_n = (n1 + n2) / (n1 * n2)
    n_tot = n1 + n2
    sigma_d2 = inv_n + delta**2 / (sp.Integer(2) * n_tot)

    d_est = delta + eps
    v_plug = inv_n + d_est**2 / (sp.Integer(2) * n_tot)
    v_star = inv_n

    # Exact expectation operator over symmetric sampling noise: E[eps]=0, E[eps^2]=sigma_d2, E[eps^3]=0
    def _exp_eps(expr: sp.Expr) -> sp.Expr:
        poly = sp.Poly(sp.expand(expr), eps)
        acc = sp.Integer(0)
        for (deg,), coef in poly.terms():
            if deg == 0:
                acc += coef
            elif deg == 2:
                acc += coef * sigma_d2
            elif deg % 2 == 1:
                acc += sp.Integer(0)
        return sp.simplify(acc)

    e_d = _exp_eps(d_est)
    e_v = _exp_eps(v_plug)
    e_dv = _exp_eps(d_est * v_plug)
    cov_d_v = sp.simplify(e_dv - e_d * e_v)
    expected_cov = sp.simplify(delta * sigma_d2 / n_tot)

    cov_d_vstar = sp.simplify(_exp_eps(d_est * v_star) - e_d * _exp_eps(v_star))
    slope_at_null = sp.simplify(sp.diff(cov_d_v, delta).subs(delta, 0))

    id_exact = sp.simplify(cov_d_v - expected_cov) == 0
    id_null_zero = sp.simplify(cov_d_v.subs(delta, 0)) == 0
    id_pos_slope = sp.simplify(slope_at_null - sp.Integer(1) / (n1 * n2)) == 0
    id_vstar_zero = cov_d_vstar == 0

    ok = bool(id_exact and id_null_zero and id_pos_slope and id_vstar_zero)
    return SymbolicPropositionResult(
        proposition_id="smd_variance_artifactual_egger_covariance",
        title="Artifactual Sampling Covariance Between Standardized Mean Difference and Plug-In Variance vs. Pustejovsky-Rodgers Modified Precision",
        domain_tags=("meta_analysis", "rsm", "psychological_bulletin", "rer", "egger", "pustejovsky", "publication_bias", "smd"),
        verified=ok,
        symbolic_identities_checked=(
            "Cov(d, v_d(d)) == delta * sigma_d^2 / (n_1 + n_2)",
            "Cov(d, v_d(d))|_{delta=0} == 0",
            "d/d(delta) Cov(d, v_d(d))|_{delta=0} == 1 / (n_1 * n_2) > 0",
            "Cov(d, v_d^*) == 0 for v_d^* = (n_1 + n_2) / (n_1 * n_2)",
        ),
        latex_statement=(
            r"\operatorname{Cov}\!\left(d,\, \frac{n_1+n_2}{n_1 n_2} + \frac{d^2}{2(n_1+n_2)}\right) "
            r"= \frac{\delta\,\sigma_d^2}{n_1+n_2} \neq 0 \;\; (\delta \neq 0), \qquad "
            r"\operatorname{Cov}\!\left(d,\, \frac{n_1+n_2}{n_1 n_2}\right) \equiv 0"
        ),
        canonical_expr_sha256=_expr_sha((cov_d_v, expected_cov, cov_d_vstar)),
        notes="Algebraically justifies Pustejovsky & Rodgers (2019) variance-stabilized modified Egger/PET-PEESE precision for SMDs.",
    )


def prove_dependent_effects_naive_variance_deflation() -> SymbolicPropositionResult:
    """Prove variance-deflation / Type-I-error inflation factor `1 + (m - 1)*rho_intra` under naive independence."""
    K_sym, m_sym = sp.symbols("K m", positive=True)
    tau2, omega2 = sp.symbols("tau^2 omega^2", nonnegative=True)
    sigma2 = sp.symbols("sigma^2", positive=True)
    rho = sp.symbols("rho", nonnegative=True)

    tot_var = tau2 + omega2 + sigma2
    intra_cov = tau2 + rho * sigma2
    rho_intra = intra_cov / tot_var

    # True variance of equal-weight grand mean across K independent clusters each of multiplicity m:
    cluster_sum_var = m_sym * tot_var + m_sym * (m_sym - 1) * intra_cov
    var_true = sp.simplify(K_sym * cluster_sum_var / (K_sym * m_sym) ** 2)
    var_naive = sp.simplify(tot_var / (K_sym * m_sym))

    deff_ratio = sp.simplify(var_true / var_naive)
    expected_deff = sp.simplify(1 + (m_sym - 1) * rho_intra)

    id_ratio = sp.simplify(deff_ratio - expected_deff) == 0
    id_m1 = sp.simplify(deff_ratio.subs(m_sym, 1) - 1) == 0
    id_indep = sp.simplify(deff_ratio.subs({tau2: 0, rho: 0}) - 1) == 0
    deriv_m = sp.simplify(sp.diff(deff_ratio, m_sym) - rho_intra) == 0
    deriv_rho = sp.simplify(sp.diff(deff_ratio, rho) - (m_sym - 1) * sigma2 / tot_var) == 0

    ok = bool(id_ratio and id_m1 and id_indep and deriv_m and deriv_rho)
    return SymbolicPropositionResult(
        proposition_id="dependent_effects_naive_variance_deflation",
        title="Multi-Outcome Meta-Analytic Variance Deflation and Design-Effect Factor Under Ignored Within-Study Dependence",
        domain_tags=("meta_analysis", "che", "rve", "cr2", "multilevel", "rsm", "psychological_bulletin", "rer"),
        verified=ok,
        symbolic_identities_checked=(
            "Var_true(mu_hat) / Var_naive(mu_hat) == 1 + (m - 1) * (tau^2 + rho * sigma^2) / (tau^2 + omega^2 + sigma^2)",
            "(m == 1) => (Var_true / Var_naive == 1)",
            "(tau^2 == 0 and rho == 0) => (Var_true / Var_naive == 1)",
            "d/dm (Var_true / Var_naive) == rho_intra and d/d(rho) (Var_true / Var_naive) == (m - 1)*sigma^2 / (tau^2 + omega^2 + sigma^2)",
        ),
        latex_statement=(
            r"\frac{\operatorname{Var}_{\mathrm{CHE}}(\hat{\mu})}{\operatorname{Var}_{\mathrm{naive}}(\hat{\mu})} "
            r"= 1 + (m - 1)\frac{\tau^2 + \rho\sigma^2}{\tau^2 + \omega^2 + \sigma^2} = \operatorname{DEFF}_{\mathrm{dep}}"
        ),
        canonical_expr_sha256=_expr_sha((var_true, var_naive, deff_ratio)),
        notes="Proves exact variance deflation when m correlated outcomes per study are pooled as independent studies, motivating CHE + CR2 RVE.",
    )


PROPOSITION_REGISTRY: dict[str, Callable[[], SymbolicPropositionResult]] = {
    "ics_iate_cate_divergence": prove_ics_iate_cate_divergence,
    "croon_attenuation_correction": prove_croon_attenuation_correction,
    "nickell_ar1_within_bias": prove_nickell_ar1_within_bias,
    "informative_weight_variance_crossover": prove_informative_weight_variance_crossover,
    "omitted_variable_cinelli_hazlett_bound": prove_omitted_variable_cinelli_hazlett_bound,
    "hierarchical_conformal_exchangeability": prove_hierarchical_conformal_exchangeability,
    "fair_cate_l2_dual_projection": prove_fair_cate_l2_dual_projection,
    "smd_variance_artifactual_egger_covariance": prove_smd_variance_artifactual_egger_covariance,
    "dependent_effects_naive_variance_deflation": prove_dependent_effects_naive_variance_deflation,
}


def select_propositions_for_study(run_dir: str | Path) -> list[str]:
    """Auto-select relevant `SymPy` propositions from study metadata & manuscript text (`$0`)."""
    rdir = Path(run_dir).resolve()
    blobs: list[str] = []
    for fname in ("frozen_protocol.json", "frozen_meta_protocol.json", "research_spec.json", "frozen_empirical_design.json", "venue_parity_report.json"):
        p = rdir / fname
        if p.is_file():
            blobs.append(p.read_text(encoding="utf-8", errors="replace")[:12000])
    if (rdir / "paper.tex").is_file():
        blobs.append((rdir / "paper.tex").read_text(encoding="utf-8", errors="replace")[:20000])
    corpus = "\n".join(blobs).lower()

    selected: list[str] = []
    if (rdir / "frozen_meta_protocol.json").is_file() or re.search(
        r"\bmeta[- ]analys|\bmetafor\b|\b3psm\b|\bpet[- ]peese\b|\bpustejovsky\b.*\btipton\b|\bhedges[' ]*g\b",
        corpus,
    ):
        selected.append("dependent_effects_naive_variance_deflation")
        selected.append("smd_variance_artifactual_egger_covariance")
    if re.search(r"\bfair(?:ness)?[- ](?:constrained|cate|policy)\b|\bfair[-_ ]cate\b|\blocation[- ]family\b", corpus):
        selected.append("fair_cate_l2_dual_projection")
    if re.search(r"\bconformal\b", corpus) or (
        not (rdir / "frozen_meta_protocol.json").is_file()
        and re.search(r"\bprediction intervals?\b", corpus)
    ):
        selected.append("hierarchical_conformal_exchangeability")
    if re.search(r"\bplausible[- ]values?\b|\bcroon\b|\bfactor[- ]scores?\b|\birt\b", corpus):
        selected.append("croon_attenuation_correction")
    if re.search(r"\bnickell\b|\bautoregressive\b|\bar\s*\(\s*1\s*\)|\bema\b|\becological momentary\b|\bdynamic[- ]panel\b|\bdsem\b", corpus):
        selected.append("nickell_ar1_within_bias")
    if re.search(r"\binformative[- ]sampling\b|\bsurvey[- ]weights?\b|\bdumouchel\b|\bkish\b", corpus):
        selected.append("informative_weight_variance_crossover")
    if re.search(r"\binformative cluster size\b|\biate\b|\bcate\b(?=.*\biate\b)|\bcluster[- ]average\b|\bequal[- ]cluster\b", corpus):
        selected.append("ics_iate_cate_divergence")
    if re.search(r"\bcinelli\b|\be[- ]values?\b|\bunmeasured confounding\b|\bdifference[- ]in[- ]differences\b", corpus):
        selected.append("omitted_variable_cinelli_hazlett_bound")

    if not selected:
        # Default track-appropriate proposition
        if (rdir / "frozen_protocol.json").is_file():
            selected.append("ics_iate_cate_divergence")
        else:
            selected.append("omitted_variable_cinelli_hazlett_bound")
    return selected


def _check_numerical_alignment(run_dir: Path) -> list[dict[str, Any]]:
    """Cross-check proved theoretical baseline properties against `results.json` cells when present."""
    checks: list[dict[str, Any]] = []
    res_p = run_dir / "results.json"
    if not res_p.is_file():
        return checks
    try:
        res = json.loads(res_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return checks

    sim_cells = res.get("simulation_cells")
    if isinstance(sim_cells, Mapping) and sim_cells:
        first_scen, first_arms = next(iter(sim_cells.items()))
        if isinstance(first_arms, Mapping) and first_arms:
            min_abs_bias = min(
                abs(float((m or {}).get("bias", 0.0)))
                for m in first_arms.values()
                if isinstance(m, Mapping)
            )
            checks.append(
                {
                    "check": "baseline_cell_consistent_arm_exists",
                    "scenario": str(first_scen),
                    "min_abs_bias": round(min_abs_bias, 6),
                    "aligned": bool(min_abs_bias <= 0.15),
                }
            )
    sens_p = run_dir / "sensitivity_results.json"
    if sens_p.is_file():
        try:
            sens = json.loads(sens_p.read_text(encoding="utf-8"))
            ub = sens.get("unmeasured_confounding_bounds") or {}
            ev = float(ub.get("e_value_point") or 0.0)
            rv = float(ub.get("cinelli_hazlett_rv_q1") or 0.0)
            checks.append(
                {
                    "check": "omitted_variable_bounds_finite_and_positive",
                    "e_value_point": round(ev, 4),
                    "cinelli_hazlett_rv_q1": round(rv, 4),
                    "aligned": bool(ev >= 1.0 and 0.0 <= rv <= 1.0),
                }
            )
        except (OSError, ValueError):
            pass
    prim_meta = res.get("primary_pooled")
    if isinstance(prim_meta, Mapping) and prim_meta.get("estimate") is not None:
        est_m = float(prim_meta["estimate"])
        pi_lo = prim_meta.get("pi_lower")
        pi_hi = prim_meta.get("pi_upper")
        ci_lo = float(prim_meta.get("ci_lower", est_m))
        ci_hi = float(prim_meta.get("ci_upper", est_m))
        pi_ok = True if (pi_lo is None or pi_hi is None) else (float(pi_lo) <= ci_lo + 1e-6 and ci_hi - 1e-6 <= float(pi_hi))
        checks.append(
            {
                "check": "meta_analysis_prediction_interval_encloses_confidence_interval",
                "estimate": round(est_m, 6),
                "ci": [round(ci_lo, 6), round(ci_hi, 6)],
                "pi": [round(float(pi_lo), 6), round(float(pi_hi), 6)] if (pi_lo is not None and pi_hi is not None) else None,
                "aligned": bool(ci_lo <= est_m <= ci_hi and pi_ok),
            }
        )
    return checks


def verify_study_symbolic_theory(
    run_dir: str | Path,
    *,
    proposition_ids: Sequence[str] | None = None,
    write_report: bool = True,
) -> SymbolicTheoryReport:
    """Run `SymPy` symbolic verification + optional `verify_theory.py` for `run_dir` (`$0.00`)."""
    rdir = Path(run_dir).resolve()
    chosen = list(proposition_ids) if proposition_ids else select_propositions_for_study(rdir)
    results: list[SymbolicPropositionResult] = []
    for pid in chosen:
        if pid not in PROPOSITION_REGISTRY:
            raise KeyError(f"Unknown symbolic proposition '{pid}'. Available: {sorted(PROPOSITION_REGISTRY)}")
        results.append(PROPOSITION_REGISTRY[pid]())

    custom_script = rdir / "verify_theory.py"
    custom_exec = False
    custom_ok = True
    custom_out = ""
    if custom_script.is_file():
        custom_exec = True
        proc = subprocess.run(
            [sys.executable, str(custom_script)],
            cwd=str(rdir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        custom_ok = proc.returncode == 0
        custom_out = ((proc.stdout or "") + (proc.stderr or "")).strip()[:2000]

    num_checks = _check_numerical_alignment(rdir)
    n_ok = sum(1 for r in results if r.verified)
    all_ok = bool(results and n_ok == len(results) and custom_ok and all(c.get("aligned", True) for c in num_checks))

    rel_rdir = str(rdir)
    try:
        rel_rdir = rdir.resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix()
    except ValueError:
        pass

    report = SymbolicTheoryReport(
        run_dir=rel_rdir,
        verified=all_ok,
        n_propositions_checked=len(results),
        n_propositions_verified=n_ok,
        propositions=results,
        custom_script_executed=custom_exec,
        custom_script_verified=custom_ok,
        custom_script_output=custom_out,
        numerical_alignment_checks=num_checks,
    )
    if write_report and rdir.is_dir():
        (rdir / "symbolic_proof_report.json").write_text(
            json.dumps(report.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
    return report
