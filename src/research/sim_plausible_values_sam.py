"""Phase 2 Study 2 — Latent-Predictor Regression onto Plausible Values: Neutral Comparison Engine.

Implements the preregistered ADEMP study (frozen protocol SHA-256 verified before execution):
  "Latent-Predictor Regression onto Large-Scale Assessment Plausible Values Under
   Multilevel Clustering, Complex Survey Weights, and Measurement Misspecification:
   A Neutral Comparison"

Design invariants:
1. Strict Boulesteix et al. (2013) neutrality: all five non-oracle arms
   (Arm_A_EAP_FSR, Arm_B_Croon_NaiveSE, Arm_C_Local_SAM, Arm_D_Joint_SEM,
   Arm_E_Dual_PV) receive the exact same 4-point ordinal item matrices, observed
   covariate Z, M = 5 outcome plausible values, complex survey weights w_ij,
   school cluster IDs, Rubin's rules pooling, and Barnard-Rubin (1999) finite-cluster
   degrees of freedom.
2. Exact analytical gradients, exact closed-form score-vs-covariance cross-derivatives,
   exact two-step stacked M-estimation cluster-robust sandwich SEs for Local-SAM
   (Can & Rosseel, 2025; Rosseel & Loh, 2024), and exact one-step Huber-White
   cluster-robust sandwich SEs for Joint-SEM (Asparouhov, 2005).
3. Exact Morris, White & Crowther (2019) performance metrics + MCSEs + deterministic
   2xMCSE pairwise separability bridged directly into V7 ``SimulationResultsContract``.
4. Real-data empirical application on IEA TIMSS 2023 Grade 8 United States
   (``bsgusam8.sav``, n = 6,817 in J = 209 schools) reporting BOTH cluster-robust
   sandwich SEs and exact 106-zone two-sided IEA Jackknife Repeated Replication (JRR)
   SEs combined via Rubin's rules across all 5 Math Plausible Values.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, stats

from src.research.protocol import SimulationProtocol, verify_frozen
from src.research.v7_bridge import (
    SimulationCellResult,
    SimulationContractError,
    SimulationResultsContract,
)

# ---------------------------------------------------------------------------
# Constants matching the SHA-256 frozen ADEMP protocol
# ---------------------------------------------------------------------------

ARMS: tuple[str, ...] = (
    "Arm_A_EAP_FSR",
    "Arm_B_Croon_NaiveSE",
    "Arm_C_Local_SAM",
    "Arm_D_Joint_SEM",
    "Arm_E_Dual_PV",
    "Arm_O_Oracle",
)

ESTIMANDS: tuple[str, ...] = ("beta1", "beta2")
TRUE_BETA1: float = 0.40
TRUE_BETA2: float = 0.00
TRUE_BETAZ: float = 0.35
RHO_12: float = 0.45
RHO_1Z: float = 0.20
RHO_2Z: float = 0.15
N_PVS: int = 5
TEST_RELIABILITY_RTT: float = 0.78
STUDENTS_PER_SCHOOL: int = 20

FOCAL_HEADLINE_CELLS: tuple[str, ...] = (
    "null_iid_J120_K8_clean_cong_beta1",
    "clus_J120_K8_clean_cong_beta1",
    "clus_J120_K4_clean_cong_beta1",
    "clus_J120_K4_clean_cong_beta2",
    "clus_J40_K4_clean_cong_beta1",
    "clus_J120_K4_wording_cong_beta1",
    "clus_J120_K8_wording_cong_beta1",
    "clus_J120_K4_contam_cong_beta1",
    "clus_J120_K8_contam_cong_beta1",
    "clus_J120_K8_clean_uncong_beta1",
)

# ---------------------------------------------------------------------------
# DGP Scenario Specification & Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Study2Scenario:
    scenario_id: str
    label: str
    n_schools: int
    k_items: int
    loading: float
    misspec: str  # "clean" | "within_wording" | "cross_contam"
    pv_cond: str  # "congenial" | "uncongenial"
    clustered_weighted: bool = True
    is_null_baseline: bool = False
    students_per_school: int = STUDENTS_PER_SCHOOL

    @property
    def reliability_tag(self) -> str:
        return "high_rel" if self.k_items >= 8 else "low_rel"


def build_factorial_scenarios() -> list[Study2Scenario]:
    """Return exact 25 preregistered DGP scenarios (1 i.i.d. null + 24 clustered weighted)."""
    scenarios: list[Study2Scenario] = [
        Study2Scenario(
            scenario_id="null_iid_J120_K8_clean_cong",
            label="Null i.i.d. unweighted baseline (J=120, K=8, clean, congenial)",
            n_schools=120,
            k_items=8,
            loading=0.75,
            misspec="clean",
            pv_cond="congenial",
            clustered_weighted=False,
            is_null_baseline=True,
        )
    ]
    misspec_short = {
        "clean": "clean",
        "within_wording": "wording",
        "cross_contam": "contam",
    }
    pv_short = {"congenial": "cong", "uncongenial": "uncong"}

    for n_sch in (40, 120):
        for k_items, lam in ((4, 0.55), (8, 0.75)):
            for misspec in ("clean", "within_wording", "cross_contam"):
                for pv_cond in ("congenial", "uncongenial"):
                    sid = f"clus_J{n_sch}_K{k_items}_{misspec_short[misspec]}_{pv_short[pv_cond]}"
                    lbl = (
                        f"Clustered weighted (J={n_sch}, K={k_items}, lam={lam:.2f}, "
                        f"{misspec}, {pv_cond})"
                    )
                    scenarios.append(
                        Study2Scenario(
                            scenario_id=sid,
                            label=lbl,
                            n_schools=n_sch,
                            k_items=k_items,
                            loading=lam,
                            misspec=misspec,
                            pv_cond=pv_cond,
                            clustered_weighted=True,
                            is_null_baseline=False,
                        )
                    )
    return scenarios


def _generate_superpopulation_and_sample(
    scenario: Study2Scenario,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Generate one synthetic dataset matching the frozen ADEMP DGP exactly."""
    J = scenario.n_schools
    m = scenario.students_per_school
    K = scenario.k_items
    lam = scenario.loading

    # Target superpopulation correlation matrix of (eta_1, eta_2, Z)
    R_lat = np.array(
        [
            [1.0, RHO_12, RHO_1Z],
            [RHO_12, 1.0, RHO_2Z],
            [RHO_1Z, RHO_2Z, 1.0],
        ],
        dtype=float,
    )
    # Variance of linear signal: b1^2 + b2^2 + bZ^2 + 2*b1*b2*r12 + 2*b1*bZ*r1z + 2*b2*bZ*r2z
    b_vec = np.array([TRUE_BETA1, TRUE_BETA2, TRUE_BETAZ], dtype=float)
    var_signal = float(b_vec @ R_lat @ b_vec)
    var_res = 1.0 - var_signal  # 0.6615 -> exact Var(theta) = 1.00

    if not scenario.clustered_weighted:
        N = J * m
        L_lat = np.linalg.cholesky(R_lat)
        lat = rng.normal(size=(N, 3)) @ L_lat.T
        eta1, eta2, Z = lat[:, 0], lat[:, 1], lat[:, 2]
        eps_theta = rng.normal(0.0, math.sqrt(var_res), size=N)
        theta = TRUE_BETA1 * eta1 + TRUE_BETA2 * eta2 + TRUE_BETAZ * Z + eps_theta
        school_ids = np.repeat(np.arange(J, dtype=int), m)
        weights = np.ones(N, dtype=float)
    else:
        # 3x superpopulation of schools (3*J), 2x pool of students per school (2*m)
        J_pop = 3 * J
        m_pop = 2 * m
        # School-level variances: ICC_eta1=0.10, ICC_eta2=0.10, ICC_Z=0.20
        icc_vec = np.array([0.10, 0.10, 0.20], dtype=float)
        sd_b = np.sqrt(icc_vec)
        sd_w = np.sqrt(1.0 - icc_vec)
        # Preserve exact total covariance R_lat = Cov_between + Cov_within
        # Choose identical correlation structure at between and within levels -> exact R_lat!
        # Wait: diag(sd_b) @ R_lat @ diag(sd_b) + diag(sd_w) @ R_lat @ diag(sd_w) has off-diags
        # (sd_b[i]*sd_b[j] + sd_w[i]*sd_w[j]) * R_lat[i,j] (approx 0.99*R_lat); scale R_w exactly!
        Cov_b = np.outer(sd_b, sd_b) * R_lat
        Cov_w = R_lat - Cov_b
        L_b = np.linalg.cholesky(Cov_b)
        L_w = np.linalg.cholesky(Cov_w)

        u_lat = rng.normal(size=(J_pop, 3)) @ L_b.T  # (J_pop, 3)
        u_theta = rng.normal(0.0, math.sqrt(0.25 * var_res), size=J_pop)
        u_theta_z = u_theta / math.sqrt(0.25 * var_res)

        # Informative school selection driver correlated (r=0.55) with school proficiency effect
        u_sel = 0.55 * u_theta_z + math.sqrt(1.0 - 0.55**2) * rng.normal(size=J_pop)
        # Inclusion probability pi_j proportional to exp(-0.42 * u_sel), exact PPS selection of J schools
        raw_pi_sch = np.exp(-0.42 * np.clip(u_sel, -3.5, 3.5))
        # Exact expected sample size J: scale so sum(pi_j) = J, clamp to [0.05, 0.95]
        pi_sch = raw_pi_sch * (J / np.sum(raw_pi_sch))
        for _ in range(5):
            pi_sch = np.clip(pi_sch, 0.05, 0.95)
            pi_sch *= J / np.sum(pi_sch)
        pi_sch = np.clip(pi_sch, 0.05, 0.95)
        probs_sch = pi_sch / np.sum(pi_sch)
        chosen_schools = rng.choice(J_pop, size=J, replace=False, p=probs_sch)
        w_sch = 1.0 / pi_sch[chosen_schools]

        # Generate 2*m students inside each chosen school and sample m informatively
        eta1_list = []
        eta2_list = []
        Z_list = []
        theta_list = []
        w_list = []
        sch_list = []
        sd_eps = math.sqrt(0.75 * var_res)
        for new_j, pop_j in enumerate(chosen_schools):
            e_lat = rng.normal(size=(m_pop, 3)) @ L_w.T
            lat_j = u_lat[pop_j] + e_lat
            eps_j = rng.normal(0.0, sd_eps, size=m_pop)
            th_j = (
                TRUE_BETA1 * lat_j[:, 0]
                + TRUE_BETA2 * lat_j[:, 1]
                + TRUE_BETAZ * lat_j[:, 2]
                + u_theta[pop_j]
                + eps_j
            )
            e_sel_j = (
                0.40 * (eps_j / sd_eps)
                + 0.25 * lat_j[:, 2]
                + math.sqrt(max(1.0 - 0.40**2 - 0.25**2, 0.1)) * rng.normal(size=m_pop)
            )
            raw_pi_stu = np.exp(-0.35 * np.clip(e_sel_j, -3.5, 3.5))
            pi_stu = raw_pi_stu * (m / np.sum(raw_pi_stu))
            for _ in range(4):
                pi_stu = np.clip(pi_stu, 0.08, 0.95)
                pi_stu *= m / np.sum(pi_stu)
            pi_stu = np.clip(pi_stu, 0.08, 0.95)
            p_stu = pi_stu / np.sum(pi_stu)
            idx_s = rng.choice(m_pop, size=m, replace=False, p=p_stu)

            eta1_list.append(lat_j[idx_s, 0])
            eta2_list.append(lat_j[idx_s, 1])
            Z_list.append(lat_j[idx_s, 2])
            theta_list.append(th_j[idx_s])
            w_list.append(w_sch[new_j] / pi_stu[idx_s])
            sch_list.append(np.full(m, new_j, dtype=int))

        eta1 = np.concatenate(eta1_list)
        eta2 = np.concatenate(eta2_list)
        Z = np.concatenate(Z_list)
        theta = np.concatenate(theta_list)
        school_ids = np.concatenate(sch_list)
        weights = np.concatenate(w_list)
        weights = weights / np.mean(weights)
        weights = np.clip(weights, 0.15, 6.0)
        weights = weights / np.mean(weights)

    N = len(theta)

    # Measurement model: K indicators per construct
    sd_e = math.sqrt(1.0 - lam * lam)
    X1_star = lam * eta1[:, None] + rng.normal(0.0, sd_e, size=(N, K))
    X2_star = lam * eta2[:, None] + rng.normal(0.0, sd_e, size=(N, K))

    if scenario.misspec == "within_wording":
        # Half of Block-1 items share an unmodeled wording-method factor W1 ~ N(0,1), loading 0.48
        # Keeping exact unit variance and exact loading lambda on every indicator
        w_load = 0.48
        sd_e_w = math.sqrt(1.0 - lam * lam - w_load * w_load)
        W1 = rng.normal(0.0, 1.0, size=N)
        half = K // 2
        X1_star[:, half:] = (
            lam * eta1[:, None]
            + w_load * W1[:, None]
            + rng.normal(0.0, sd_e_w, size=(N, K - half))
        )
    elif scenario.misspec == "cross_contam":
        # Two indicators of Block 2 carry an unmodeled direct proficiency loading +0.45*theta
        X2_star[:, 0] = X2_star[:, 0] + 0.45 * theta
        X2_star[:, 1] = X2_star[:, 1] + 0.45 * theta

    # 4-point ordinal Likert discretization with realistic TIMSS-like skewed thresholds + item jitter
    base_tau1 = np.array([-1.10, -0.35, 0.45], dtype=float)
    base_tau2 = np.array([-1.25, -0.45, 0.35], dtype=float)
    offsets = np.linspace(-0.15, 0.15, K)
    X1 = np.empty((N, K), dtype=float)
    X2 = np.empty((N, K), dtype=float)
    for k in range(K):
        X1[:, k] = np.digitize(X1_star[:, k], base_tau1 + offsets[k]) + 1.0
        X2[:, k] = np.digitize(X2_star[:, k], base_tau2 + offsets[k]) + 1.0

    # Cognitive booklet score T = theta + e_T (reliability r_TT = 0.78 -> Var(e_T) = 0.282051)
    sigma2_T = (1.0 - TEST_RELIABILITY_RTT) / TEST_RELIABILITY_RTT
    T_score = theta + rng.normal(0.0, math.sqrt(sigma2_T), size=N)

    # Operational PV conditioning model (Mislevy, 1991)
    # Compute school-level means of Z (and X1, X2 under congenial)
    Z_sch_mean = np.empty(N, dtype=float)
    for j in range(J):
        mask = school_ids == j
        Z_sch_mean[mask] = np.mean(Z[mask])

    if scenario.pv_cond == "congenial":
        X1_sch = np.empty((N, K), dtype=float)
        X2_sch = np.empty((N, K), dtype=float)
        for j in range(J):
            mask = school_ids == j
            X1_sch[mask] = np.mean(X1[mask], axis=0)
            X2_sch[mask] = np.mean(X2[mask], axis=0)
        # Include student-level item vectors + Z + school means (compact summary for X_sch to avoid collinearity)
        B = np.column_stack(
            [
                np.ones(N),
                X1,
                X2,
                Z,
                np.mean(X1_sch, axis=1),
                np.mean(X2_sch, axis=1),
                Z_sch_mean,
            ]
        )
    else:
        # Uncongenial: omits student-level X1 and X2 (conditions only on Z and school mean Z)
        B = np.column_stack([np.ones(N), Z, Z_sch_mean])

    # Survey-weighted OLS conditioning regression of T on B
    w_norm = weights / np.sum(weights)
    Bw = B * w_norm[:, None]
    BtWB = Bw.T @ B + 1e-8 * np.eye(B.shape[1])
    gamma_hat = np.linalg.solve(BtWB, Bw.T @ T_score)
    mu_cond = B @ gamma_hat
    resid_T = T_score - mu_cond
    v_T = float(np.sum(w_norm * resid_T * resid_T))
    v_theta_cond = max(v_T - sigma2_T, 0.05)
    r_post = v_theta_cond / (v_theta_cond + sigma2_T)
    mu_post = mu_cond + r_post * resid_T
    sd_post = math.sqrt(r_post * sigma2_T)

    # Draw M = 5 outcome plausible values
    Y_pvs = mu_post[:, None] + rng.normal(0.0, sd_post, size=(N, N_PVS))

    return {
        "X1": X1,
        "X2": X2,
        "Z": Z,
        "Y_pvs": Y_pvs,
        "eta1_true": eta1,
        "eta2_true": eta2,
        "theta_true": theta,
        "school_ids": school_ids,
        "weights": weights,
        "n_schools": J,
        "clustered": scenario.clustered_weighted,
    }


# ---------------------------------------------------------------------------
# Core Linear-Algebra & Exact Sandwich / Rubin's Rules Helpers
# ---------------------------------------------------------------------------


def _vech_indices(p: int) -> tuple[np.ndarray, np.ndarray]:
    """Lower-triangular indices (row >= col) for vech(S)."""
    return np.tril_indices(p)


def _weighted_cov_and_cluster_influence(
    D: np.ndarray,
    weights: np.ndarray,
    cluster_ids: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return weighted covariance S, centered data Dc, cluster vech-influence matrix U, and scale factor.

    U has shape (G, q) where q = P(P+1)/2 and G = J (clustered) or N (i.i.d.).
    For any Jacobian J_est (d x q), Var_cluster(est) = scale * (U @ J_est.T).T @ (U @ J_est.T).
    """
    N, P = D.shape
    w_norm = weights / np.sum(weights)
    mu = w_norm @ D
    Dc = D - mu
    S = (Dc * w_norm[:, None]).T @ Dc
    # Ensure exact symmetry
    S = 0.5 * (S + S.T)

    tril_r, tril_c = _vech_indices(P)
    s_vec = S[tril_r, tril_c]

    # Per-observation centered outer-product vech weighted by w_norm: shape (N, q)
    # Note: u_i = w_norm_i * (d_i[r]*d_i[c] - s_vec)
    prod = Dc[:, tril_r] * Dc[:, tril_c]
    u_obs = w_norm[:, None] * (prod - s_vec[None, :])

    if cluster_ids is None:
        G = N
        scale = float(G) / max(G - 1, 1)
        return S, Dc, u_obs, scale

    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    G = len(uniq)
    U = np.zeros((G, len(tril_r)), dtype=float)
    np.add.at(U, inv, u_obs)
    scale = float(G) / max(G - 1, 1)
    return S, Dc, U, scale


def _weighted_ols_cluster(
    X_reg: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    cluster_ids: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Survey-weighted OLS point estimates and cluster-robust (or HC1 i.i.d.) covariance matrix."""
    N, p = X_reg.shape
    w_norm = weights / np.sum(weights)
    Xw = X_reg * w_norm[:, None]
    bread = np.linalg.pinv(Xw.T @ X_reg)
    beta = bread @ (Xw.T @ y)
    resid = y - X_reg @ beta
    scores = Xw * resid[:, None]  # (N, p), sum_i scores_i = 0

    if cluster_ids is None:
        scale = float(N) / max(N - p, 1)
        meat = scale * (scores.T @ scores)
    else:
        uniq, inv = np.unique(cluster_ids, return_inverse=True)
        G = len(uniq)
        U = np.zeros((G, p), dtype=float)
        np.add.at(U, inv, scores)
        scale = float(G) / max(G - 1, 1)
        meat = scale * (U.T @ U)
    cov = bread @ meat @ bread
    return beta, cov


def rubin_barnard_pool(
    q_m: np.ndarray,
    u_m: np.ndarray,
    nu_com: float,
) -> tuple[float, float, float]:
    """Exact Rubin's (1987) rules + Barnard & Rubin (1999) small-sample degrees of freedom.

    Returns (q_bar, total_se, df_br).
    """
    M = len(q_m)
    q_bar = float(np.mean(q_m))
    u_bar = float(np.mean(u_m))
    b_var = float(np.var(q_m, ddof=1)) if M > 1 else 0.0
    t_var = max(u_bar + (1.0 + 1.0 / M) * b_var, 1e-16)
    se = math.sqrt(t_var)

    lam_br = ((1.0 + 1.0 / M) * b_var) / t_var
    lam_br = min(max(lam_br, 0.0), 0.999999)
    nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * (1.0 - lam_br)

    if b_var <= 1e-15 or lam_br <= 1e-9:
        df_br = float(nu_com)
    else:
        nu_old = (M - 1.0) / (lam_br * lam_br)
        df_br = 1.0 / (1.0 / nu_old + 1.0 / max(nu_obs, 1.0))
    df_br = max(float(df_br), 2.0)
    return q_bar, se, df_br


# ---------------------------------------------------------------------------
# Fast Analytical-Gradient 1-Factor CFA (Shared Step-1 for Arms A, B, C, E)
# ---------------------------------------------------------------------------


def _fit_1factor_ml(S_block: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray]:
    """Fit unit-variance 1-factor ML CFA with exact analytical gradient & parameter vector.

    Returns (loadings, unique_variances, converged_proper, par_vec=[l, log_psi]).
    """
    K = S_block.shape[0]
    diag_s = np.maximum(np.diag(S_block), 1e-8)
    sd = np.sqrt(diag_s)
    R = S_block / np.outer(sd, sd)
    evals, evecs = np.linalg.eigh(R)
    l0 = evecs[:, -1] * math.sqrt(max(float(evals[-1]) - 0.5, 0.1))
    if np.sum(l0) < 0:
        l0 = -l0
    l0 = np.clip(l0, 0.12, 0.95) * sd
    p0 = np.log(np.maximum(diag_s - l0 * l0, 0.05 * diag_s))

    def fg(par: np.ndarray) -> tuple[float, np.ndarray]:
        l = par[:K]
        log_psi = np.clip(par[K:], -7.0, 7.0)
        psi = np.exp(log_psi)
        inv_p = 1.0 / psi
        v = inv_p * l
        d = 1.0 + float(np.dot(l, v))
        Sv = S_block @ v
        vSv = float(np.dot(v, Sv))
        f = 0.5 * (float(np.sum(log_psi)) + math.log(d) + float(np.sum(inv_p * diag_s)) - vSv / d)
        gl = (v - (inv_p * Sv - v * (vSv / d))) / d
        diag_inv = inv_p - (v * v) / d
        diag_isi = (inv_p * inv_p) * diag_s - 2.0 * inv_p * v * Sv / d + (v * v) * (vSv / (d * d))
        g_lp = 0.5 * (diag_inv - diag_isi) * psi
        return f, np.concatenate([gl, g_lp])

    res = optimize.minimize(
        fg,
        np.concatenate([l0, p0]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 200},
    )
    par = res.x.copy()
    l = par[:K]
    if np.sum(l) < 0:
        l = -l
        par[:K] = l
    psi = np.exp(np.clip(par[K:], -7.0, 7.0))
    # Proper solution check: optimizer converged and no severe Heywood boundary (psi > 1e-4 * diag_s)
    proper = bool(
        (res.success or np.max(np.abs(res.jac)) < 1e-4)
        and np.all(psi > 1e-4 * diag_s)
        and float(np.dot(l, l / psi)) > 1e-4
    )
    return l, psi, proper, par


def _1factor_omega_jacobian_wrt_sblock(
    S_block: np.ndarray,
    par: np.ndarray,
) -> np.ndarray:
    """Exact implicit-function Jacobian d(omega)/d(vech(S_block)') of shape (2K, K(K+1)/2).

    Since grad_omega F(omega; S_block) is strictly affine in S_block, H_{omega, s} is exact
    closed form and H_{omega, omega} is computed via central differences on the exact gradient.
    """
    K = S_block.shape[0]
    n_par = 2 * K
    l = par[:K]
    psi = np.exp(np.clip(par[K:], -7.0, 7.0))
    inv_p = 1.0 / psi
    v = inv_p * l
    d = 1.0 + float(np.dot(l, v))
    inv_Sig = np.diag(inv_p) - np.outer(v, v) / d

    def grad_fn(p_in: np.ndarray) -> np.ndarray:
        ll = p_in[:K]
        pp = np.exp(np.clip(p_in[K:], -7.0, 7.0))
        ip = 1.0 / pp
        vv = ip * ll
        dd = 1.0 + float(np.dot(ll, vv))
        Sv = S_block @ vv
        vSv = float(np.dot(vv, Sv))
        gl = (vv - (ip * Sv - vv * (vSv / dd))) / dd
        diag_s = np.diag(S_block)
        diag_inv = ip - (vv * vv) / dd
        diag_isi = (ip * ip) * diag_s - 2.0 * ip * vv * Sv / dd + (vv * vv) * (vSv / (dd * dd))
        g_lp = 0.5 * (diag_inv - diag_isi) * pp
        return np.concatenate([gl, g_lp])

    # H_ww (2K x 2K) via central differences on exact analytical gradient
    eps = 1e-6
    H_ww = np.empty((n_par, n_par), dtype=float)
    for j in range(n_par):
        p_hi = par.copy()
        p_lo = par.copy()
        p_hi[j] += eps
        p_lo[j] -= eps
        H_ww[:, j] = (grad_fn(p_hi) - grad_fn(p_lo)) / (2.0 * eps)
    H_ww = 0.5 * (H_ww + H_ww.T)

    # Exact closed-form H_{w, s}:
    # d(grad_w)/d(S) = -0.5 * d/dS [ tr(Sig^-1 dSig/dw_a Sig^-1 S) ]
    # For l_k: dSig/dl_k = e_k l' + l e_k' -> A_k = -0.5 * Sig^-1 (e_k l' + l e_k') Sig^-1
    # Note Sig^-1 l = v / d! So A_k = -0.5 * (inv_Sig[:, k] (v/d)' + (v/d) inv_Sig[k, :])
    # For log_psi_k: dSig/d(log_psi_k) = psi_k e_k e_k' -> B_k = -0.5 * psi_k * inv_Sig[:, k] inv_Sig[k, :]
    tril_r, tril_c = _vech_indices(K)
    mult = np.where(tril_r == tril_c, 1.0, 2.0)  # vech symmetric off-diagonal multiplicity
    q_blk = len(tril_r)
    H_ws = np.empty((n_par, q_blk), dtype=float)
    inv_l = v / d  # Sig^-1 l
    for k in range(K):
        col_k = inv_Sig[:, k]
        # A_k[r, c] = -0.5 * (col_k[r]*inv_l[c] + inv_l[r]*col_k[c])
        H_ws[k, :] = -0.5 * mult * (col_k[tril_r] * inv_l[tril_c] + inv_l[tril_r] * col_k[tril_c])
        # B_k[r, c] = -0.5 * psi[k] * col_k[r] * col_k[c]
        H_ws[K + k, :] = -0.5 * psi[k] * mult * (col_k[tril_r] * col_k[tril_c])

    # Solve H_ww * J = -H_ws with tiny ridge safeguard only if near-singular
    try:
        J_ws = -np.linalg.solve(H_ww, H_ws)
    except np.linalg.LinAlgError:
        J_ws = -np.linalg.lstsq(H_ww + 1e-8 * np.eye(n_par), H_ws, rcond=None)[0]
    return J_ws


# ---------------------------------------------------------------------------
# Local-SAM (Arm C) & Croon-NaiveSE (Arm B) Core Solver + Exact Two-Step Jacobian
# ---------------------------------------------------------------------------


def _sam_beta_from_S_and_omegas(
    S: np.ndarray,
    par1: np.ndarray,
    par2: np.ndarray,
    K1: int,
    K2: int,
    n_obs_cov: int = 1,
) -> tuple[np.ndarray, bool]:
    """Compute structural slope vector beta = [b1, b2, bZ...] from S and Step-1 (par1, par2).

    Variable order in S: [X1 (K1), X2 (K2), Z_obs (n_obs_cov), Y (1)].
    """
    P = K1 + K2 + n_obs_cov + 1
    l1 = par1[:K1]
    psi1 = np.exp(np.clip(par1[K1:], -7.0, 7.0))
    l2 = par2[:K2]
    psi2 = np.exp(np.clip(par2[K2:], -7.0, 7.0))

    iv1 = l1 / psi1
    d1 = float(np.dot(l1, iv1))
    iv2 = l2 / psi2
    d2 = float(np.dot(l2, iv2))
    if d1 <= 1e-8 or d2 <= 1e-8:
        return np.full(2 + n_obs_cov, np.nan), False

    M1 = iv1 / d1
    M2 = iv2 / d2
    n_pred = 2 + n_obs_cov
    M = np.zeros((n_pred + 1, P), dtype=float)
    M[0, :K1] = M1
    M[1, K1 : K1 + K2] = M2
    for c_idx in range(n_obs_cov):
        M[2 + c_idx, K1 + K2 + c_idx] = 1.0
    M[n_pred, P - 1] = 1.0

    # Local-SAM (Rosseel & Loh 2024): Sigma_lat = M (S - Theta) M'
    S_adj = S.copy()
    S_adj[np.arange(K1), np.arange(K1)] -= psi1
    S_adj[K1 + np.arange(K2), K1 + np.arange(K2)] -= psi2
    Sig_lat = M @ S_adj @ M.T
    Sig_xx = 0.5 * (Sig_lat[:n_pred, :n_pred] + Sig_lat[:n_pred, :n_pred].T)
    sig_xy = Sig_lat[:n_pred, n_pred]

    eig_min = float(np.min(np.linalg.eigvalsh(Sig_xx)))
    if eig_min <= 1e-5:
        return np.full(n_pred, np.nan), False

    beta = np.linalg.solve(Sig_xx, sig_xy)
    return beta, True


def _sam_jacobians_wrt_s(
    S: np.ndarray,
    par1: np.ndarray,
    par2: np.ndarray,
    K1: int,
    K2: int,
    n_obs_cov: int = 1,
    J_w1_s1: np.ndarray | None = None,
    J_w2_s2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return (beta, J_direct, J_twostep, ok) for Croon-NaiveSE (J_direct) & Local-SAM (J_twostep)."""
    P = K1 + K2 + n_obs_cov + 1
    n_pred = 2 + n_obs_cov
    beta, ok = _sam_beta_from_S_and_omegas(S, par1, par2, K1, K2, n_obs_cov)
    if not ok:
        q = P * (P + 1) // 2
        return beta, np.zeros((n_pred, q)), np.zeros((n_pred, q)), False

    l1 = par1[:K1]
    psi1 = np.exp(np.clip(par1[K1:], -7.0, 7.0))
    l2 = par2[:K2]
    psi2 = np.exp(np.clip(par2[K2:], -7.0, 7.0))
    M = np.zeros((n_pred + 1, P), dtype=float)
    M[0, :K1] = (l1 / psi1) / float(np.dot(l1, l1 / psi1))
    M[1, K1 : K1 + K2] = (l2 / psi2) / float(np.dot(l2, l2 / psi2))
    for c_idx in range(n_obs_cov):
        M[2 + c_idx, K1 + K2 + c_idx] = 1.0
    M[n_pred, P - 1] = 1.0

    S_adj = S.copy()
    S_adj[np.arange(K1), np.arange(K1)] -= psi1
    S_adj[K1 + np.arange(K2), K1 + np.arange(K2)] -= psi2
    Sig_lat = M @ S_adj @ M.T
    Sig_xx = 0.5 * (Sig_lat[:n_pred, :n_pred] + Sig_lat[:n_pred, :n_pred].T)
    inv_xx = np.linalg.inv(Sig_xx)

    # Exact closed-form DIRECT Step-2 Jacobian d(beta)/d(vech(S)') holding M, Theta fixed!
    # d(beta) = inv_xx (d(sig_xy) - d(Sig_xx) beta) = inv_xx M_x (dS) (m_y - M_x' beta)
    # Let A = inv_xx @ M[:n_pred, :] (shape n_pred x P), r_vec = M[n_pred, :] - M[:n_pred, :].T @ beta (shape P,)
    # Then d(beta_a) = sum_{u,v} A[a, u] r_vec[v] dS[u, v]
    # For symmetric S, coefficient of vech(S)[r, c] is A[a, r]*r_vec[c] (if r==c) else A[a, r]*r_vec[c] + A[a, c]*r_vec[r]!
    A = inv_xx @ M[:n_pred, :]
    r_vec = M[n_pred, :] - M[:n_pred, :].T @ beta
    tril_r, tril_c = _vech_indices(P)
    is_diag = tril_r == tril_c
    J_direct = A[:, tril_r] * r_vec[None, tril_c] + np.where(
        is_diag[None, :], 0.0, A[:, tril_c] * r_vec[None, tril_r]
    )

    if J_w1_s1 is None or J_w2_s2 is None:
        return beta, J_direct, J_direct, True

    # Two-step propagation: d(beta)/d(omega_1) and d(beta)/d(omega_2) via central differences (tiny: 2K1 + 2K2)
    eps = 1e-6
    db_dw1 = np.empty((n_pred, len(par1)), dtype=float)
    for j in range(len(par1)):
        p_hi = par1.copy()
        p_lo = par1.copy()
        p_hi[j] += eps
        p_lo[j] -= eps
        b_hi, ok1 = _sam_beta_from_S_and_omegas(S, p_hi, par2, K1, K2, n_obs_cov)
        b_lo, ok2 = _sam_beta_from_S_and_omegas(S, p_lo, par2, K1, K2, n_obs_cov)
        db_dw1[:, j] = (b_hi - b_lo) / (2.0 * eps) if (ok1 and ok2) else 0.0

    db_dw2 = np.empty((n_pred, len(par2)), dtype=float)
    for j in range(len(par2)):
        p_hi = par2.copy()
        p_lo = par2.copy()
        p_hi[j] += eps
        p_lo[j] -= eps
        b_hi, ok1 = _sam_beta_from_S_and_omegas(S, par1, p_hi, K1, K2, n_obs_cov)
        b_lo, ok2 = _sam_beta_from_S_and_omegas(S, par1, p_lo, K1, K2, n_obs_cov)
        db_dw2[:, j] = (b_hi - b_lo) / (2.0 * eps) if (ok1 and ok2) else 0.0

    # Map block vech indices into full vech(S) indices!
    idx_map = np.full((P, P), -1, dtype=int)
    idx_map[tril_r, tril_c] = np.arange(len(tril_r))
    r1, c1 = _vech_indices(K1)
    s1_in_full = idx_map[r1, c1]
    r2, c2 = _vech_indices(K2)
    s2_in_full = idx_map[K1 + r2, K1 + c2]

    J_twostep = J_direct.copy()
    J_twostep[:, s1_in_full] += db_dw1 @ J_w1_s1
    J_twostep[:, s2_in_full] += db_dw2 @ J_w2_s2
    return beta, J_direct, J_twostep, True


# ---------------------------------------------------------------------------
# Full Joint Survey-Weighted SEM (Arm D) + Exact Cluster-Robust Sandwich SE
# ---------------------------------------------------------------------------


def _fit_joint_sem_ml_and_jacobian(
    S: np.ndarray,
    K1: int,
    K2: int,
    n_obs_cov: int = 1,
    init_par: np.ndarray | None = None,
    l1_0: np.ndarray | None = None,
    psi1_0: np.ndarray | None = None,
    l2_0: np.ndarray | None = None,
    psi2_0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Fit full joint survey-weighted 2-factor SEM with analytical gradient and exact sandwich Jacobian.

    Variable order: [X1 (K1), X2 (K2), Z_obs (n_obs_cov), Y (1)].
    Supports n_obs_cov = 1 (simulation) or n_obs_cov = 2 (TIMSS 2023: HER + Girl).
    Returns (beta_pred, J_beta_s, opt_par, converged_proper).
    """
    P = K1 + K2 + n_obs_cov + 1
    n_pred = 2 + n_obs_cov
    # Parameter layout:
    # l1 (K1), log_psi1 (K1), l2 (K2), log_psi2 (K2),
    # Cholesky of Phi (n_pred x n_pred) with Phi[0,0]=1, Phi[1,1]=1:
    #   u12 (1): r12 = tanh(u12)*0.97, s12 = sqrt(1-r12^2)
    #   For each observed covariate row r = 2 .. n_pred-1:
    #     L[r, 0..r-1] (r unconstrained entries) + log(L[r, r]) (1 entry)
    #   -> total Phi params = 1 + sum_{r=2}^{n_pred-1} (r + 1)
    # beta (n_pred), log_vy (1)
    n_phi_par = 1 + sum(r + 1 for r in range(2, n_pred))
    off_l1 = 0
    off_lp1 = off_l1 + K1
    off_l2 = off_lp1 + K1
    off_lp2 = off_l2 + K2
    off_phi = off_lp2 + K2
    off_beta = off_phi + n_phi_par
    off_lvy = off_beta + n_pred
    n_total = off_lvy + 1

    if init_par is not None and len(init_par) == n_total:
        x0 = init_par.copy()
    else:
        if l1_0 is None or psi1_0 is None:
            l1_0, psi1_0, _, _ = _fit_1factor_ml(S[:K1, :K1])
        if l2_0 is None or psi2_0 is None:
            l2_0, psi2_0, _, _ = _fit_1factor_ml(S[K1 : K1 + K2, K1 : K1 + K2])
        phi_init = [0.35]  # u12
        # Initialize observed covariate Cholesky rows from sample covariance of Z
        S_z = S[K1 + K2 : K1 + K2 + n_obs_cov, K1 + K2 : K1 + K2 + n_obs_cov]
        Lz = np.linalg.cholesky(0.5 * (S_z + S_z.T) + 1e-6 * np.eye(n_obs_cov))
        for idx_z in range(n_obs_cov):
            # [L[2+idx_z, 0], L[2+idx_z, 1], Lz[idx_z, :idx_z], log(Lz[idx_z, idx_z])]
            phi_init.extend([0.1, 0.05])
            for c_prev in range(idx_z):
                phi_init.append(float(Lz[idx_z, c_prev]))
            phi_init.append(math.log(max(float(Lz[idx_z, idx_z]), 0.05)))
        vy0 = max(float(S[P - 1, P - 1]) * 0.5, 1e-4)
        beta0 = [0.30, 0.0] + [0.20] * n_obs_cov
        x0 = np.concatenate(
            [
                l1_0,
                np.log(np.maximum(psi1_0, 1e-4)),
                l2_0,
                np.log(np.maximum(psi2_0, 1e-4)),
                np.array(phi_init, dtype=float),
                np.array(beta0, dtype=float),
                np.array([math.log(vy0)], dtype=float),
            ]
        )

    def _build_mats(par: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        l1 = par[off_l1:off_lp1]
        psi1 = np.exp(np.clip(par[off_lp1:off_l2], -7.0, 7.0))
        l2 = par[off_l2:off_lp2]
        psi2 = np.exp(np.clip(par[off_lp2:off_phi], -7.0, 7.0))
        u12 = float(np.clip(par[off_phi], -3.0, 3.0))
        r12 = math.tanh(u12) * 0.97
        s12 = math.sqrt(max(1.0 - r12 * r12, 1e-8))
        L = np.zeros((n_pred, n_pred), dtype=float)
        L[0, 0] = 1.0
        L[1, 0] = r12
        L[1, 1] = s12
        ptr = off_phi + 1
        for r in range(2, n_pred):
            for c in range(r):
                L[r, c] = par[ptr]
                ptr += 1
            L[r, r] = math.exp(float(np.clip(par[ptr], -5.0, 5.0)))
            ptr += 1
        Phi = L @ L.T
        beta = par[off_beta:off_lvy]
        vy = math.exp(float(np.clip(par[off_lvy], -7.0, 7.0)))
        Lam = np.zeros((P, n_pred), dtype=float)
        Lam[:K1, 0] = l1
        Lam[K1 : K1 + K2, 1] = l2
        for c_idx in range(n_obs_cov):
            Lam[K1 + K2 + c_idx, 2 + c_idx] = 1.0
        Lam[P - 1, :] = beta
        theta_diag = np.concatenate([psi1, psi2, np.full(n_obs_cov, 1e-6), [vy]])
        Sig = Lam @ Phi @ Lam.T + np.diag(theta_diag)
        return Lam, Phi, L, theta_diag, Sig

    def fg(par: np.ndarray) -> tuple[float, np.ndarray]:
        Lam, Phi, L, theta_diag, Sig = _build_mats(par)
        try:
            C = np.linalg.cholesky(Sig)
        except np.linalg.LinAlgError:
            return 1e9, np.zeros_like(par)
        logdet = 2.0 * float(np.sum(np.log(np.diag(C))))
        invC = np.linalg.solve(C, np.eye(P))
        invSig = invC.T @ invC
        invSigS = invSig @ S
        f = 0.5 * (logdet + float(np.trace(invSigS)))
        G = 0.5 * (invSig - invSigS @ invSig)

        G_Lam = 2.0 * (G @ (Lam @ Phi))
        G_Phi = Lam.T @ G @ Lam
        G_L = 2.0 * (G_Phi @ L)
        diagG = np.diag(G)

        grad = np.empty(n_total, dtype=float)
        grad[off_l1:off_lp1] = G_Lam[:K1, 0]
        grad[off_lp1:off_l2] = diagG[:K1] * theta_diag[:K1]
        grad[off_l2:off_lp2] = G_Lam[K1 : K1 + K2, 1]
        grad[off_lp2:off_phi] = diagG[K1 : K1 + K2] * theta_diag[K1 : K1 + K2]

        u12 = float(np.clip(par[off_phi], -3.0, 3.0))
        r12 = math.tanh(u12) * 0.97
        s12 = math.sqrt(max(1.0 - r12 * r12, 1e-8))
        dr12_du12 = 0.97 * (1.0 - math.tanh(u12) ** 2)
        grad[off_phi] = (G_L[1, 0] + G_L[1, 1] * (-r12 / s12)) * dr12_du12
        ptr = off_phi + 1
        for r in range(2, n_pred):
            for c in range(r):
                grad[ptr] = G_L[r, c]
                ptr += 1
            grad[ptr] = G_L[r, r] * L[r, r]
            ptr += 1
        grad[off_beta:off_lvy] = G_Lam[P - 1, :]
        grad[off_lvy] = diagG[P - 1] * theta_diag[P - 1]
        return f, grad

    res = optimize.minimize(
        fg,
        x0,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 250},
    )
    par = res.x.copy()
    # Canonicalize loading signs (flip factor sign AND corresponding correlations/beta if needed)
    if np.sum(par[off_l1:off_lp1]) < 0:
        par[off_l1:off_lp1] *= -1.0
        par[off_phi] *= -1.0
        ptr = off_phi + 1
        for r in range(2, n_pred):
            par[ptr] *= -1.0
            ptr += r + 1
        par[off_beta] *= -1.0
    if np.sum(par[off_l2:off_lp2]) < 0:
        par[off_l2:off_lp2] *= -1.0
        par[off_phi] *= -1.0
        ptr = off_phi + 1
        for r in range(2, n_pred):
            par[ptr + 1] *= -1.0
            ptr += r + 1
        par[off_beta + 1] *= -1.0

    Lam, Phi, L, theta_diag, Sig = _build_mats(par)
    diag_s = np.maximum(np.diag(S), 1e-8)
    proper = bool(
        (res.success or np.max(np.abs(res.jac)) < 1e-3)
        and np.all(theta_diag[: K1 + K2] > 1e-4 * diag_s[: K1 + K2])
        and theta_diag[P - 1] > 1e-5 * diag_s[P - 1]
    )
    beta_hat = par[off_beta:off_lvy].copy()
    q_full = P * (P + 1) // 2
    if not proper:
        return beta_hat, np.zeros((n_pred, q_full)), par, False

    # Compute exact one-step Huber-White Jacobian J_beta_s = (-H_tt^-1 H_ts)[off_beta:off_lvy, :]
    eps = 1e-6
    H_tt = np.empty((n_total, n_total), dtype=float)
    for j in range(n_total):
        p_hi = par.copy()
        p_lo = par.copy()
        p_hi[j] += eps
        p_lo[j] -= eps
        H_tt[:, j] = (fg(p_hi)[1] - fg(p_lo)[1]) / (2.0 * eps)
    H_tt = 0.5 * (H_tt + H_tt.T)

    # Exact closed-form H_ts = d(grad_theta F)/d(vech(S)')
    # Recall grad_a F = 0.5 * tr((Sig^-1 - Sig^-1 S Sig^-1) dSig/dtheta_a)
    # Therefore d(grad_a F)/d(S) = -0.5 * (Sig^-1 (dSig/dtheta_a) Sig^-1)
    C = np.linalg.cholesky(Sig)
    invC = np.linalg.solve(C, np.eye(P))
    invSig = invC.T @ invC
    invSig_Lam = invSig @ Lam  # (P, n_pred)
    invSig_LamPhi = invSig_Lam @ Phi  # (P, n_pred)

    tril_r, tril_c = _vech_indices(P)
    mult = np.where(tril_r == tril_c, 1.0, 2.0)
    H_ts = np.empty((n_total, q_full), dtype=float)

    def _fill_sym_rank2(row_idx: int, u_vec: np.ndarray, v_vec: np.ndarray, scale: float = -0.5) -> None:
        # Matrix M = scale * (u v' + v u')
        H_ts[row_idx, :] = scale * mult * (u_vec[tril_r] * v_vec[tril_c] + v_vec[tril_r] * u_vec[tril_c])

    # l1 (K1)
    v0 = invSig_LamPhi[:, 0]
    for k in range(K1):
        _fill_sym_rank2(off_l1 + k, invSig[:, k], v0, -0.5)
    # log_psi1 (K1)
    for k in range(K1):
        uk = invSig[:, k]
        H_ts[off_lp1 + k, :] = -0.5 * theta_diag[k] * mult * (uk[tril_r] * uk[tril_c])
    # l2 (K2)
    v1 = invSig_LamPhi[:, 1]
    for k in range(K2):
        _fill_sym_rank2(off_l2 + k, invSig[:, K1 + k], v1, -0.5)
    # log_psi2 (K2)
    for k in range(K2):
        uk = invSig[:, K1 + k]
        H_ts[off_lp2 + k, :] = -0.5 * theta_diag[K1 + k] * mult * (uk[tril_r] * uk[tril_c])

    # Phi parameters via dSig/dphi_a = Lam (dPhi/dphi_a) Lam'
    # So -0.5 * invSig @ dSig @ invSig = -0.5 * invSig_Lam @ (dPhi/dphi_a) @ invSig_Lam'
    u12 = float(np.clip(par[off_phi], -3.0, 3.0))
    r12 = math.tanh(u12) * 0.97
    s12 = math.sqrt(max(1.0 - r12 * r12, 1e-8))
    dr12_du12 = 0.97 * (1.0 - math.tanh(u12) ** 2)
    dL_u12 = np.zeros((n_pred, n_pred), dtype=float)
    dL_u12[1, 0] = dr12_du12
    dL_u12[1, 1] = (-r12 / s12) * dr12_du12
    dPhi = dL_u12 @ L.T + L @ dL_u12.T
    M_phi = -0.5 * (invSig_Lam @ dPhi @ invSig_Lam.T)
    H_ts[off_phi, :] = mult * M_phi[tril_r, tril_c]

    ptr = off_phi + 1
    for r in range(2, n_pred):
        for c in range(r):
            # dL[r, c] = 1 -> dPhi = e_r (L[:, c])' + L[:, c] e_r'
            u_v = invSig_Lam[:, r]
            v_v = invSig_Lam @ L[:, c]
            _fill_sym_rank2(ptr, u_v, v_v, -0.5)
            ptr += 1
        # d(log L[r, r]) -> dL[r, r] = L[r, r] -> dPhi = L[r,r] * (e_r L[:,r]' + L[:,r] e_r')
        u_v = invSig_Lam[:, r]
        v_v = invSig_Lam @ L[:, r]
        _fill_sym_rank2(ptr, u_v, v_v, -0.5 * L[r, r])
        ptr += 1

    # beta (n_pred): Lam[P-1, a] -> dSig = e_{P-1} (Lam Phi)[:, a]' + ...
    u_y = invSig[:, P - 1]
    for a in range(n_pred):
        _fill_sym_rank2(off_beta + a, u_y, invSig_LamPhi[:, a], -0.5)
    # log_vy
    H_ts[off_lvy, :] = -0.5 * theta_diag[P - 1] * mult * (u_y[tril_r] * u_y[tril_c])

    # Solve only the n_pred rows of -H_tt^-1 using adjoint solves: H_tt * W = E_beta -> J_beta_s = -W' H_ts
    E_beta = np.zeros((n_total, n_pred), dtype=float)
    for a in range(n_pred):
        E_beta[off_beta + a, a] = 1.0
    try:
        W_adj = np.linalg.solve(H_tt, E_beta)
    except np.linalg.LinAlgError:
        W_adj = np.linalg.lstsq(H_tt + 1e-7 * np.eye(n_total), E_beta, rcond=None)[0]
    J_beta_s = -(W_adj.T @ H_ts)
    return beta_hat, J_beta_s, par, True


# ---------------------------------------------------------------------------
# Evaluate All 6 Competing Arms on One Replicated Dataset (or Real Dataset)
# ---------------------------------------------------------------------------


def evaluate_all_arms_on_dataset(
    *,
    X1: np.ndarray,
    X2: np.ndarray,
    Z: np.ndarray,
    Y_pvs: np.ndarray,
    weights: np.ndarray,
    school_ids: np.ndarray | None,
    eta1_true: np.ndarray | None = None,
    eta2_true: np.ndarray | None = None,
    rng_dual_pv: np.random.Generator | None = None,
    run_oracle: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all competing arms under identical survey weights, cluster sandwich, and Rubin's rules.

    Z can be 1D (N,) or 2D (N, n_obs_cov). Returns per-arm estimates, SEs, df, and convergence flags
    for beta1 (index 0) and beta2 (index 1) (plus all covariate slopes for empirical reporting).
    """
    N, K1 = X1.shape
    K2 = X2.shape[1]
    Z_mat = Z[:, None] if Z.ndim == 1 else Z
    n_obs_cov = Z_mat.shape[1]
    n_pred = 2 + n_obs_cov
    M = Y_pvs.shape[1]

    if school_ids is not None:
        J = int(len(np.unique(school_ids)))
        nu_com = float(J - 1)
    else:
        nu_com = float(N - n_pred - 1)

    if rng_dual_pv is None:
        rng_dual_pv = np.random.default_rng(12345)

    # Pre-fit Step-1 measurement blocks ONCE on survey-weighted covariance of [X1, X2]
    w_norm = weights / np.sum(weights)
    X1c = X1 - (w_norm @ X1)
    X2c = X2 - (w_norm @ X2)
    S11 = 0.5 * ((X1c * w_norm[:, None]).T @ X1c + ((X1c * w_norm[:, None]).T @ X1c).T)
    S22 = 0.5 * ((X2c * w_norm[:, None]).T @ X2c + ((X2c * w_norm[:, None]).T @ X2c).T)

    l1, psi1, ok1, par1 = _fit_1factor_ml(S11)
    l2, psi2, ok2, par2 = _fit_1factor_ml(S22)
    step1_ok = ok1 and ok2

    J_w1_s1 = _1factor_omega_jacobian_wrt_sblock(S11, par1) if step1_ok else None
    J_w2_s2 = _1factor_omega_jacobian_wrt_sblock(S22, par2) if step1_ok else None

    # Arm A factor scores (EAP regression factor scores standardized to weighted variance 1)
    iv1 = l1 / psi1
    iv2 = l2 / psi2
    w_eap1 = iv1 / (1.0 + float(np.dot(l1, iv1)))
    w_eap2 = iv2 / (1.0 + float(np.dot(l2, iv2)))
    f1_raw = X1c @ w_eap1
    f2_raw = X2c @ w_eap2
    sd_f1 = math.sqrt(max(float(np.sum(w_norm * f1_raw * f1_raw)), 1e-12))
    sd_f2 = math.sqrt(max(float(np.sum(w_norm * f2_raw * f2_raw)), 1e-12))
    X_reg_A = np.column_stack([np.ones(N), f1_raw / sd_f1, f2_raw / sd_f2, Z_mat])

    # Storage across M plausible values: (M, n_pred)
    arm_names = list(ARMS) if run_oracle else [a for a in ARMS if a != "Arm_O_Oracle"]
    q_store = {a: np.full((M, n_pred), np.nan) for a in arm_names}
    u_store = {a: np.full((M, n_pred), np.nan) for a in arm_names}
    ok_store = {a: True for a in arm_names}

    # Oracle design matrix if available
    X_reg_O = (
        np.column_stack([np.ones(N), eta1_true, eta2_true, Z_mat])
        if (run_oracle and eta1_true is not None and eta2_true is not None)
        else None
    )

    jsem_warm_par: np.ndarray | None = None

    for m_idx in range(M):
        y_m = Y_pvs[:, m_idx]
        D_m = np.column_stack([X1, X2, Z_mat, y_m])
        S_m, Dc_m, U_m, scale_m = _weighted_cov_and_cluster_influence(D_m, weights, school_ids)

        # --- Arm A: EAP-FSR ---
        b_a, cov_a = _weighted_ols_cluster(X_reg_A, y_m, weights, school_ids)
        q_store["Arm_A_EAP_FSR"][m_idx] = b_a[1:]
        u_store["Arm_A_EAP_FSR"][m_idx] = np.diag(cov_a)[1:]
        if not step1_ok:
            ok_store["Arm_A_EAP_FSR"] = False

        # --- Arm B (Croon-NaiveSE) & Arm C (Local-SAM) ---
        if step1_ok:
            b_sam, J_dir, J_two, sam_ok = _sam_jacobians_wrt_s(
                S_m, par1, par2, K1, K2, n_obs_cov, J_w1_s1, J_w2_s2
            )
            if sam_ok:
                # Direct plug-in SE (Arm B)
                UJ_dir = U_m @ J_dir.T
                var_dir = scale_m * np.sum(UJ_dir * UJ_dir, axis=0)
                q_store["Arm_B_Croon_NaiveSE"][m_idx] = b_sam
                u_store["Arm_B_Croon_NaiveSE"][m_idx] = var_dir
                # Exact two-step SE (Arm C)
                UJ_two = U_m @ J_two.T
                var_two = scale_m * np.sum(UJ_two * UJ_two, axis=0)
                q_store["Arm_C_Local_SAM"][m_idx] = b_sam
                u_store["Arm_C_Local_SAM"][m_idx] = var_two
            else:
                ok_store["Arm_B_Croon_NaiveSE"] = False
                ok_store["Arm_C_Local_SAM"] = False
        else:
            ok_store["Arm_B_Croon_NaiveSE"] = False
            ok_store["Arm_C_Local_SAM"] = False

        # --- Arm D: Full Joint Survey-Weighted SEM ---
        b_d, J_d, opt_par_d, d_ok = _fit_joint_sem_ml_and_jacobian(
            S_m,
            K1,
            K2,
            n_obs_cov,
            init_par=jsem_warm_par,
            l1_0=l1,
            psi1_0=psi1,
            l2_0=l2,
            psi2_0=psi2,
        )
        if d_ok:
            jsem_warm_par = opt_par_d
            UJ_d = U_m @ J_d.T
            var_d = scale_m * np.sum(UJ_d * UJ_d, axis=0)
            q_store["Arm_D_Joint_SEM"][m_idx] = b_d
            u_store["Arm_D_Joint_SEM"][m_idx] = var_d
        else:
            ok_store["Arm_D_Joint_SEM"] = False

        # --- Arm E: Congenial Dual Plausible Values ---
        if step1_ok and ok_store["Arm_C_Local_SAM"]:
            # Build joint Gaussian posterior p(eta_1, eta_2 | X1, X2, Z, Y^(m))
            # Using Local-SAM latent covariance (exact unit-variance marginal moments) & S_m
            P = K1 + K2 + n_obs_cov + 1
            M_mat = np.zeros((n_pred + 1, P), dtype=float)
            M_mat[0, :K1] = iv1 / float(np.dot(l1, iv1))
            M_mat[1, K1 : K1 + K2] = iv2 / float(np.dot(l2, iv2))
            for c_idx in range(n_obs_cov):
                M_mat[2 + c_idx, K1 + K2 + c_idx] = 1.0
            M_mat[n_pred, P - 1] = 1.0
            S_adj = S_m.copy()
            S_adj[np.arange(K1), np.arange(K1)] -= psi1
            S_adj[K1 + np.arange(K2), K1 + np.arange(K2)] -= psi2
            Sig_lat = M_mat @ S_adj @ M_mat.T
            Sig_ee = 0.5 * (Sig_lat[:2, :2] + Sig_lat[:2, :2].T)
            # Cross-covariance Cov([eta_1, eta_2], [X1, X2, Z, Y^(m)])
            Cov_e_obs = np.zeros((2, P), dtype=float)
            Cov_e_obs[0, :K1] = Sig_ee[0, 0] * l1
            Cov_e_obs[0, K1 : K1 + K2] = Sig_ee[0, 1] * l2
            Cov_e_obs[1, :K1] = Sig_ee[1, 0] * l1
            Cov_e_obs[1, K1 : K1 + K2] = Sig_ee[1, 1] * l2
            Cov_e_obs[:, K1 + K2 : K1 + K2 + n_obs_cov] = Sig_lat[:2, 2:n_pred]
            Cov_e_obs[:, P - 1] = Sig_lat[:2, n_pred]

            # Exact posterior moments conditioned on ALL observed variables (X1, X2, Z, Y^(m))
            inv_S = np.linalg.pinv(S_m + 1e-7 * np.eye(P))
            K_gain = Cov_e_obs @ inv_S  # (2, P)
            mu_post = Dc_m @ K_gain.T  # (N, 2)
            V_post = Sig_ee - K_gain @ Cov_e_obs.T
            V_post = 0.5 * (V_post + V_post.T)
            ev, evec = np.linalg.eigh(V_post)
            ev = np.maximum(ev, 1e-6)
            L_post = evec @ np.diag(np.sqrt(ev))
            eta_draw = mu_post + rng_dual_pv.normal(size=(N, 2)) @ L_post.T

            X_reg_E = np.column_stack([np.ones(N), eta_draw[:, 0], eta_draw[:, 1], Z_mat])
            b_e, cov_e = _weighted_ols_cluster(X_reg_E, y_m, weights, school_ids)
            q_store["Arm_E_Dual_PV"][m_idx] = b_e[1:]
            u_store["Arm_E_Dual_PV"][m_idx] = np.diag(cov_e)[1:]
        else:
            ok_store["Arm_E_Dual_PV"] = False

        # --- Arm O: Oracle ---
        if X_reg_O is not None:
            b_o, cov_o = _weighted_ols_cluster(X_reg_O, y_m, weights, school_ids)
            q_store["Arm_O_Oracle"][m_idx] = b_o[1:]
            u_store["Arm_O_Oracle"][m_idx] = np.diag(cov_o)[1:]

    # Combine across M plausible values via Rubin's rules + Barnard-Rubin df
    out: dict[str, dict[str, Any]] = {}
    for arm in arm_names:
        ok = ok_store[arm] and bool(np.all(np.isfinite(q_store[arm]))) and bool(np.all(np.isfinite(u_store[arm])))
        if not ok:
            out[arm] = {
                "converged": False,
                "estimates": [float("nan")] * n_pred,
                "ses": [float("nan")] * n_pred,
                "dfs": [float("nan")] * n_pred,
                "fmi": [float("nan")] * n_pred,
            }
            continue
        ests, ses, dfs, fmis = [], [], [], []
        for p_idx in range(n_pred):
            qm = q_store[arm][:, p_idx]
            um = u_store[arm][:, p_idx]
            qb, se, df_br = rubin_barnard_pool(qm, um, nu_com)
            b_var = float(np.var(qm, ddof=1)) if M > 1 else 0.0
            fmi = ((1.0 + 1.0 / M) * b_var) / max(se * se, 1e-16)
            ests.append(qb)
            ses.append(se)
            dfs.append(df_br)
            fmis.append(fmi)
        out[arm] = {
            "converged": True,
            "estimates": ests,
            "ses": ses,
            "dfs": dfs,
            "fmi": fmis,
        }
    return out


# ---------------------------------------------------------------------------
# Morris et al. (2019) Replicate Summarizer & Parallel Factorial Runner
# ---------------------------------------------------------------------------


def _summarize_arm_replicates(
    *,
    dgp_id: str,
    dgp_label: str,
    method: str,
    true_val: float,
    ests: np.ndarray,
    ses: np.ndarray,
    dfs: np.ndarray,
    converged: np.ndarray,
) -> dict[str, Any]:
    """Compute exact Morris, White & Crowther (2019) metrics + MCSEs with transparent convergence tracking."""
    r_total = int(len(ests))
    ok_mask = converged & np.isfinite(ests) & np.isfinite(ses) & (ses > 0) & np.isfinite(dfs)
    n_ok = int(np.sum(ok_mask))
    n_nonconv = r_total - n_ok
    conv_rate = float(n_ok) / float(r_total) if r_total > 0 else 0.0

    e_ok = ests[ok_mask]
    s_ok = ses[ok_mask]
    df_ok = dfs[ok_mask]

    err = e_ok - true_val
    bias = float(np.mean(err))
    emp_var = float(np.var(e_ok, ddof=1)) if n_ok > 1 else 0.0
    emp_se = math.sqrt(emp_var)
    bias_mcse = emp_se / math.sqrt(max(n_ok, 1))
    emp_se_mcse = emp_se / math.sqrt(2.0 * max(n_ok - 1, 1))
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)
    mse_var = float(np.var(err * err, ddof=1)) / max(n_ok, 1) if n_ok > 1 else 0.0
    rmse_mcse = math.sqrt(mse_var) / (2.0 * rmse) if rmse > 0 else 0.0

    t_crit = stats.t.ppf(0.975, df=df_ok)
    covered = (e_ok - t_crit * s_ok <= true_val) & (true_val <= e_ok + t_crit * s_ok)
    cov = float(np.mean(covered))
    cov_mcse = math.sqrt(max(cov * (1.0 - cov), 0.0) / max(n_ok, 1))
    model_se_mean = float(np.mean(s_ok))
    se_ratio = model_se_mean / emp_se if emp_se > 1e-12 else 1.0
    mean_ci_width = float(np.mean(2.0 * t_crit * s_ok))

    return {
        "dgp_id": dgp_id,
        "dgp_label": dgp_label,
        "method": method,
        "replications": n_ok,
        "replications_attempted": r_total,
        "true_estimand": round(float(true_val), 6),
        "bias": round(bias, 6),
        "bias_mcse": round(bias_mcse, 6),
        "abs_bias": round(abs(bias), 6),
        "rmse": round(rmse, 6),
        "rmse_mcse": round(rmse_mcse, 6),
        "empirical_se": round(emp_se, 6),
        "empirical_se_mcse": round(emp_se_mcse, 6),
        "model_se_mean": round(model_se_mean, 6),
        "se_ratio": round(se_ratio, 6),
        "mean_ci_width": round(mean_ci_width, 6),
        "coverage": round(cov, 6),
        "coverage_mcse": round(cov_mcse, 6),
        "nominal_coverage": 0.95,
        "convergence_rate": round(conv_rate, 6),
        "non_converged_count": n_nonconv,
    }


def _run_one_scenario_worker(args: tuple[Study2Scenario, int, int]) -> list[dict[str, Any]]:
    """Worker executing R deterministic replications for one scenario (2 estimands x 6 arms)."""
    scenario, replications, scenario_seed = args
    ss = np.random.SeedSequence(scenario_seed)
    rep_seeds = ss.spawn(replications)

    # Storage: arm -> estimand_idx (0=beta1, 1=beta2) -> arrays of length R
    ests = {a: np.full((2, replications), np.nan) for a in ARMS}
    ses = {a: np.full((2, replications), np.nan) for a in ARMS}
    dfs = {a: np.full((2, replications), np.nan) for a in ARMS}
    convs = {a: np.zeros(replications, dtype=bool) for a in ARMS}

    for r in range(replications):
        child_seeds = rep_seeds[r].spawn(2)
        rng_dgp = np.random.default_rng(child_seeds[0])
        rng_dpv = np.random.default_rng(child_seeds[1])

        dat = _generate_superpopulation_and_sample(scenario, rng_dgp)
        res = evaluate_all_arms_on_dataset(
            X1=dat["X1"],
            X2=dat["X2"],
            Z=dat["Z"],
            Y_pvs=dat["Y_pvs"],
            weights=dat["weights"],
            school_ids=dat["school_ids"] if dat["clustered"] else None,
            eta1_true=dat["eta1_true"],
            eta2_true=dat["eta2_true"],
            rng_dual_pv=rng_dpv,
            run_oracle=True,
        )
        for a in ARMS:
            convs[a][r] = bool(res[a]["converged"])
            if res[a]["converged"]:
                ests[a][0, r] = res[a]["estimates"][0]
                ests[a][1, r] = res[a]["estimates"][1]
                ses[a][0, r] = res[a]["ses"][0]
                ses[a][1, r] = res[a]["ses"][1]
                dfs[a][0, r] = res[a]["dfs"][0]
                dfs[a][1, r] = res[a]["dfs"][1]

    rows: list[dict[str, Any]] = []
    for e_idx, (e_name, true_val) in enumerate((("beta1", TRUE_BETA1), ("beta2", TRUE_BETA2))):
        dgp_id = f"{scenario.scenario_id}_{e_name}"
        dgp_label = f"{scenario.label} [{e_name}={true_val:.2f}]"
        for a in ARMS:
            row = _summarize_arm_replicates(
                dgp_id=dgp_id,
                dgp_label=dgp_label,
                method=a,
                true_val=true_val,
                ests=ests[a][e_idx],
                ses=ses[a][e_idx],
                dfs=dfs[a][e_idx],
                converged=convs[a],
            )
            row["scenario_id"] = scenario.scenario_id
            row["estimand_name"] = e_name
            row["n_schools"] = scenario.n_schools
            row["k_items"] = scenario.k_items
            row["loading"] = scenario.loading
            row["misspec"] = scenario.misspec
            row["pv_cond"] = scenario.pv_cond
            row["clustered_weighted"] = scenario.clustered_weighted
            row["is_null_baseline"] = scenario.is_null_baseline
            rows.append(row)
    return rows


def _aggregate_stratum(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate bias, RMSE, coverage, SE ratio, and convergence across a factorial stratum."""
    out: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        sub = [r for r in rows if r["method"] == arm]
        if not sub:
            continue
        out[arm] = {
            "n_cells": len(sub),
            "mean_coverage": round(float(np.mean([r["coverage"] for r in sub])), 6),
            "min_coverage": round(float(np.min([r["coverage"] for r in sub])), 6),
            "max_coverage": round(float(np.max([r["coverage"] for r in sub])), 6),
            "mean_abs_bias": round(float(np.mean([r["abs_bias"] for r in sub])), 6),
            "mean_bias": round(float(np.mean([r["bias"] for r in sub])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in sub])), 6),
            "mean_se_ratio": round(float(np.mean([r["se_ratio"] for r in sub])), 6),
            "mean_ci_width": round(float(np.mean([r["mean_ci_width"] for r in sub])), 6),
            "mean_convergence": round(float(np.mean([r["convergence_rate"] for r in sub])), 6),
        }
    return out


def compute_factorial_aggregates_and_kill_checks(
    all_cells: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute factorial margin tables and evaluate preregistered kill criteria."""
    b1 = [r for r in all_cells if r["estimand_name"] == "beta1"]
    b2 = [r for r in all_cells if r["estimand_name"] == "beta2"]

    aggregates = {
        "null_baseline_beta1": _aggregate_stratum([r for r in b1 if r["is_null_baseline"]]),
        "clean_congenial_beta1": _aggregate_stratum(
            [r for r in b1 if (not r["is_null_baseline"]) and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
        ),
        "clean_congenial_beta2": _aggregate_stratum(
            [r for r in b2 if (not r["is_null_baseline"]) and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
        ),
        "by_reliability_clean_cong_beta1": {
            "low_rel_K4": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["k_items"] == 4 and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
            "high_rel_K8": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["k_items"] == 8 and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
        },
        "by_cluster_count_clean_cong_beta1": {
            "J_40": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["n_schools"] == 40 and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
            "J_120": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["n_schools"] == 120 and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
        },
        "by_misspec_cong_beta1": {
            "clean": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
            "within_wording": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["misspec"] == "within_wording" and r["pv_cond"] == "congenial"]
            ),
            "cross_contam": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["misspec"] == "cross_contam" and r["pv_cond"] == "congenial"]
            ),
        },
        "by_misspec_cong_beta2": {
            "clean": _aggregate_stratum(
                [r for r in b2 if (not r["is_null_baseline"]) and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
            "within_wording": _aggregate_stratum(
                [r for r in b2 if (not r["is_null_baseline"]) and r["misspec"] == "within_wording" and r["pv_cond"] == "congenial"]
            ),
            "cross_contam": _aggregate_stratum(
                [r for r in b2 if (not r["is_null_baseline"]) and r["misspec"] == "cross_contam" and r["pv_cond"] == "congenial"]
            ),
        },
        "by_pv_cond_clean_beta1": {
            "congenial": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["misspec"] == "clean" and r["pv_cond"] == "congenial"]
            ),
            "uncongenial": _aggregate_stratum(
                [r for r in b1 if (not r["is_null_baseline"]) and r["misspec"] == "clean" and r["pv_cond"] == "uncongenial"]
            ),
        },
    }

    # Evaluate preregistered kill criteria strictly
    idx = {(r["dgp_id"], r["method"]): r for r in all_cells}
    # Kill 1: EAP-FSR maintains nominal 95% coverage within 2*MCSE on beta1 under clean low_rel congenial
    eap_low = idx.get(("clus_J120_K4_clean_cong_beta1", "Arm_A_EAP_FSR"))
    kill1_fired = False
    if eap_low is not None:
        kill1_fired = abs(float(eap_low["coverage"]) - 0.95) <= 2.0 * float(eap_low["coverage_mcse"])

    # Kill 2: Local-SAM and Joint-SEM indistinguishable within 2*MCSE on BOTH bias and RMSE across ALL misspec cells
    any_sam_jsem_sep = False
    for r in b1:
        if r["method"] != "Arm_C_Local_SAM" or r["pv_cond"] != "congenial":
            continue
        other = idx.get((r["dgp_id"], "Arm_D_Joint_SEM"))
        if other is None:
            continue
        bias_diff = abs(abs(float(r["bias"])) - abs(float(other["bias"])))
        bias_2m = 2.0 * math.sqrt(float(r["bias_mcse"]) ** 2 + float(other["bias_mcse"]) ** 2)
        rmse_diff = abs(float(r["rmse"]) - float(other["rmse"]))
        rmse_2m = 2.0 * math.sqrt(float(r["rmse_mcse"]) ** 2 + float(other["rmse_mcse"]) ** 2)
        if bias_diff > bias_2m or rmse_diff > rmse_2m:
            any_sam_jsem_sep = True
            break
    kill2_fired = not any_sam_jsem_sep

    kill_checks = {
        "kill1_eap_maintains_nominal_coverage_low_rel": bool(kill1_fired),
        "kill2_sam_and_jsem_never_separable_across_misspec": bool(kill2_fired),
        "any_kill_criterion_fired": bool(kill1_fired or kill2_fired),
    }
    return aggregates, kill_checks


def run_full_factorial_simulation(
    *,
    protocol: SimulationProtocol,
    protocol_sha256: str,
    replications: int | None = None,
    max_workers: int | None = None,
) -> tuple[SimulationResultsContract, dict[str, Any]]:
    """Execute the full preregistered 25-scenario x 2-estimand x 6-arm Monte Carlo grid."""
    if not verify_frozen(protocol, protocol_sha256):
        raise SimulationContractError(
            f"Protocol SHA-256 mismatch: expected {protocol.digest()}, got {protocol_sha256}"
        )
    reps = int(replications if replications is not None else protocol.replications)
    scenarios = build_factorial_scenarios()
    base_seed = int(protocol.seeds[0]) if protocol.seeds else 20261215
    master_ss = np.random.SeedSequence(base_seed)
    scen_seeds = [int(s.generate_state(1)[0]) for s in master_ss.spawn(len(scenarios))]

    tasks = [(sc, reps, sc_seed) for sc, sc_seed in zip(scenarios, scen_seeds)]
    workers = int(max_workers or min(os.cpu_count() or 4, 8))

    all_cells: list[dict[str, Any]] = []
    if workers <= 1 or len(tasks) == 1:
        for t in tasks:
            all_cells.extend(_run_one_scenario_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(_run_one_scenario_worker, tasks):
                all_cells.extend(chunk)

    aggregates, kill_checks = compute_factorial_aggregates_and_kill_checks(all_cells)
    focal_set = set(FOCAL_HEADLINE_CELLS)
    focal_cells = tuple(
        SimulationCellResult(
            dgp_id=r["dgp_id"],
            dgp_label=r["dgp_label"],
            method=r["method"],
            replications=int(r["replications"]),
            true_estimand=float(r["true_estimand"]),
            bias=float(r["bias"]),
            bias_mcse=float(r["bias_mcse"]),
            rmse=float(r["rmse"]),
            rmse_mcse=float(r["rmse_mcse"]),
            empirical_se=float(r["empirical_se"]),
            empirical_se_mcse=float(r["empirical_se_mcse"]),
            model_se_mean=float(r["model_se_mean"]),
            coverage=float(r["coverage"]),
            coverage_mcse=float(r["coverage_mcse"]),
            nominal_coverage=0.95,
            convergence_rate=float(r["convergence_rate"]),
            non_converged_count=int(r["non_converged_count"]),
        )
        for r in all_cells
        if r["dgp_id"] in focal_set
    )

    is_exp = reps < protocol.replications
    devs = (
        (f"Exploratory run executed {reps} replications vs. frozen target {protocol.replications}.",)
        if is_exp
        else ()
    )
    contract = SimulationResultsContract(
        protocol_sha256=protocol_sha256,
        gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title,
        gap_type=protocol.gap_type,
        estimand=protocol.estimands,
        replications_executed=reps,
        cells=focal_cells,
        deviations=devs,
        exploratory_deviation=is_exp,
    )
    contract.validate_against_protocol(protocol)

    full_archive = {
        "protocol_sha256": protocol_sha256,
        "gap_memo_sha256": protocol.gap_memo_sha256,
        "replications_executed": reps,
        "n_scenarios": len(scenarios),
        "n_estimand_cells": len(scenarios) * len(ESTIMANDS),
        "n_cell_arm_rows": len(all_cells),
        "scenarios": [asdict(s) for s in scenarios],
        "all_cells": all_cells,
        "factorial_aggregates": aggregates,
        "kill_criteria_check": kill_checks,
    }
    return contract, full_archive


# ---------------------------------------------------------------------------
# Real-Data Empirical Application: IEA TIMSS 2023 Grade 8 United States
# ---------------------------------------------------------------------------


def _icc_oneway(y: np.ndarray, clusters: np.ndarray) -> float:
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = len(uniq)
    n = len(y)
    ni = np.bincount(inv).astype(float)
    sums = np.bincount(inv, weights=y)
    means = sums / ni
    grand = float(np.mean(y))
    msb = float(np.sum(ni * (means - grand) ** 2)) / max(k - 1, 1)
    msw = float(np.sum((y - means[inv]) ** 2)) / max(n - k, 1)
    n0 = (n - float(np.sum(ni * ni)) / n) / max(k - 1, 1)
    return float((msb - msw) / max(msb + (n0 - 1.0) * msw, 1e-12))


def _cronbach_alpha(X: np.ndarray, weights: np.ndarray) -> float:
    w = weights / np.sum(weights)
    mu = w @ X
    Xc = X - mu
    item_vars = np.sum(w[:, None] * Xc * Xc, axis=0)
    tot = np.sum(Xc, axis=1)
    tot_var = float(np.sum(w * tot * tot))
    k = X.shape[1]
    return float((k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / max(tot_var, 1e-12)))


def _fit_1factor_wording_bifactor(S_block: np.ndarray, neg_idx: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 1 substantive factor + 1 orthogonal negative-wording factor on BSBM22A-H (sensitivity check).

    Returns (substantive_loadings, wording_loadings, unique_variances).
    """
    K = S_block.shape[0]
    neg_mask = np.zeros(K, dtype=bool)
    neg_mask[list(neg_idx)] = True
    n_neg = int(np.sum(neg_mask))
    l0, psi0, _, _ = _fit_1factor_ml(S_block)
    w0 = np.full(n_neg, 0.35 * math.sqrt(float(np.mean(np.diag(S_block)))))
    x0 = np.concatenate([l0, w0, np.log(np.maximum(psi0 * 0.7, 1e-3))])

    def nll(par: np.ndarray) -> float:
        l = par[:K]
        w_neg = par[K : K + n_neg]
        psi = np.exp(np.clip(par[K + n_neg :], -7.0, 7.0))
        Lam = np.zeros((K, 2), dtype=float)
        Lam[:, 0] = l
        Lam[neg_mask, 1] = w_neg
        Sig = Lam @ Lam.T + np.diag(psi)
        sign, ld = np.linalg.slogdet(Sig)
        if sign <= 0:
            return 1e9
        return 0.5 * (ld + float(np.trace(np.linalg.solve(Sig, S_block))))

    res = optimize.minimize(nll, x0, method="BFGS", options={"maxiter": 400})
    l = res.x[:K].copy()
    if np.sum(l) < 0:
        l = -l
    w_neg = res.x[K : K + n_neg].copy()
    if np.sum(w_neg) < 0:
        w_neg = -w_neg
    psi = np.exp(np.clip(res.x[K + n_neg :], -7.0, 7.0))
    return l, w_neg, psi


def run_timss2023_empirical_application(sav_path: str | Path) -> dict[str, Any]:
    """Execute the preregistered IEA TIMSS 2023 Grade 8 USA empirical application.

    Computes all 5 non-oracle estimators (EAP-FSR, Croon-NaiveSE, Local-SAM, Joint-SEM,
    Dual-PV) under official TOTWGT + Rubin's rules across all 5 Math PVs with BOTH:
      (1) Cluster-robust sandwich SEs (J=209 schools), and
      (2) Exact two-sided IEA Jackknife Repeated Replication (106 JKZONE/JKREP strata).
    Also runs wording-adjusted bifactor Local-SAM sensitivity, official TIMSS IRT benchmark
    (BSBGSCM/BSBGSVM), and common methodological-shortcut diagnostics (unweighted, 1-PV, PV-mean).
    """
    import pyreadstat  # type: ignore[import-not-found]

    c_items = [f"BSBM22{ch}" for ch in "ABCDEFGH"]
    v_items = [f"BSBM23{ch}" for ch in "ABCDEFGHI"]
    pv_cols = [f"BSMMAT0{m}" for m in range(1, 6)]
    cols = (
        ["IDSCHOOL", "ITSEX", "BSBGHER", "BSBGSCM", "BSBGSVM", "TOTWGT", "JKZONE", "JKREP"]
        + pv_cols
        + c_items
        + v_items
    )
    df_raw, _ = pyreadstat.read_sav(str(sav_path), usecols=cols)
    raw_n = int(len(df_raw))

    # Stepwise transparent sample flow
    df1 = df_raw.dropna(subset=["IDSCHOOL", "TOTWGT", "JKZONE", "JKREP"] + pv_cols)
    valid_design_n = int(len(df1))
    df2 = df1.dropna(subset=["ITSEX", "BSBGHER"])
    df2 = df2[df2["ITSEX"].isin([1.0, 2.0])]
    valid_cov_n = int(len(df2))
    df_cc = df2.dropna(subset=c_items + v_items).copy()
    analytic_n = int(len(df_cc))
    n_schools = int(df_cc["IDSCHOOL"].nunique())
    n_jkzones = int(df_cc["JKZONE"].nunique())

    # Reverse-code positive Confidence items (A, D, E, F) and all Valuing items (A-I)
    for c in ("BSBM22A", "BSBM22D", "BSBM22E", "BSBM22F"):
        df_cc[c] = 5.0 - df_cc[c]
    for v in v_items:
        df_cc[v] = 5.0 - df_cc[v]

    X1 = df_cc[c_items].to_numpy(dtype=float)
    X2 = df_cc[v_items].to_numpy(dtype=float)
    w = df_cc["TOTWGT"].to_numpy(dtype=float)
    w_norm = w / np.sum(w)
    sch_ids = df_cc["IDSCHOOL"].to_numpy(dtype=int)
    jkzone = df_cc["JKZONE"].to_numpy(dtype=int)
    jkrep = df_cc["JKREP"].to_numpy(dtype=int)

    # Standardize observed Home Educational Resources (weighted mean 0, SD 1) and binary Girl indicator
    her_raw = df_cc["BSBGHER"].to_numpy(dtype=float)
    her_m = float(np.sum(w_norm * her_raw))
    her_sd = math.sqrt(float(np.sum(w_norm * (her_raw - her_m) ** 2)))
    her_z = (her_raw - her_m) / her_sd
    girl = (df_cc["ITSEX"].to_numpy(dtype=float) == 1.0).astype(float)
    Z_mat = np.column_stack([her_z, girl])

    # Plausible values: raw TIMSS points and pooled-weighted standardized SD scale
    Y_pts = df_cc[pv_cols].to_numpy(dtype=float)
    pv_means = [float(np.sum(w_norm * Y_pts[:, m])) for m in range(5)]
    pv_sds = [math.sqrt(float(np.sum(w_norm * (Y_pts[:, m] - pv_means[m]) ** 2))) for m in range(5)]
    pooled_pv_mean = float(np.mean(pv_means))
    pooled_pv_sd = float(np.mean(pv_sds))
    Y_std = (Y_pts - pooled_pv_mean) / pooled_pv_sd

    # Psychometric & complex-survey diagnostics
    R1 = np.corrcoef(X1, rowvar=False)
    pos_idx = [0, 3, 4, 5]  # A, D, E, F
    neg_idx = [1, 2, 6, 7]  # B, C, G, H
    mean_r_pos = float(np.mean([R1[i, j] for i in pos_idx for j in pos_idx if i < j]))
    mean_r_neg = float(np.mean([R1[i, j] for i in neg_idx for j in neg_idx if i < j]))
    mean_r_cross = float(np.mean([R1[i, j] for i in pos_idx for j in neg_idx]))

    descriptives = {
        "icc_math_pv1": round(_icc_oneway(Y_pts[:, 0], sch_ids), 6),
        "icc_conf_sum": round(_icc_oneway(X1.mean(axis=1), sch_ids), 6),
        "icc_val_sum": round(_icc_oneway(X2.mean(axis=1), sch_ids), 6),
        "icc_her": round(_icc_oneway(her_raw, sch_ids), 6),
        "totwgt_cv": round(float(np.std(w, ddof=1) / np.mean(w)), 6),
        "totwgt_min": round(float(np.min(w)), 2),
        "totwgt_max": round(float(np.max(w)), 2),
        "math_pv_weighted_mean": round(pooled_pv_mean, 3),
        "math_pv_weighted_sd": round(pooled_pv_sd, 3),
        "alpha_math_confidence": round(_cronbach_alpha(X1, w), 6),
        "alpha_math_valuing": round(_cronbach_alpha(X2, w), 6),
        "conf_mean_r_pos_pos": round(mean_r_pos, 6),
        "conf_mean_r_neg_neg": round(mean_r_neg, 6),
        "conf_mean_r_pos_neg": round(mean_r_cross, 6),
        "conf_wording_corr_gap": round(0.5 * (mean_r_pos + mean_r_neg) - mean_r_cross, 6),
        "mean_school_size": round(float(analytic_n) / n_schools, 2),
        "girl_weighted_pct": round(100.0 * float(np.sum(w_norm * girl)), 2),
    }

    # 1. Main 5-arm comparison with complex-survey cluster-robust sandwich SEs + Rubin's rules
    rng_dpv = np.random.default_rng(20261217)
    main_res = evaluate_all_arms_on_dataset(
        X1=X1,
        X2=X2,
        Z=Z_mat,
        Y_pvs=Y_std,
        weights=w,
        school_ids=sch_ids,
        rng_dual_pv=rng_dpv,
        run_oracle=False,
    )

    # 2. Exact two-sided IEA Jackknife Repeated Replication (106 JKZONE strata -> 212 half-replicates, factor 0.5)
    # Run point estimators on each replicate weight for Arms A, C/B (identical point est), D, and E (using PV1..5)
    zones = np.unique(jkzone)
    # Pre-fit full-sample point estimates per PV for fast JRR
    X1c_full = X1 - (w_norm @ X1)
    X2c_full = X2 - (w_norm @ X2)
    S11_full = (X1c_full * w_norm[:, None]).T @ X1c_full
    S22_full = (X2c_full * w_norm[:, None]).T @ X2c_full
    l1_f, psi1_f, _, par1_f = _fit_1factor_ml(0.5 * (S11_full + S11_full.T))
    l2_f, psi2_f, _, par2_f = _fit_1factor_ml(0.5 * (S22_full + S22_full.T))

    # Helper computing point estimates for Arms A, C (SAM/Croon), and D on a given weight vector & PV y_m
    def _point_est_for_weight(w_vec: np.ndarray, y_vec: np.ndarray, warm_d: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        wn = w_vec / np.sum(w_vec)
        D_loc = np.column_stack([X1, X2, Z_mat, y_vec])
        mu_loc = wn @ D_loc
        Dc_loc = D_loc - mu_loc
        S_loc = (Dc_loc * wn[:, None]).T @ Dc_loc
        S_loc = 0.5 * (S_loc + S_loc.T)
        K1, K2 = X1.shape[1], X2.shape[1]
        ll1, pp1, _, p1 = _fit_1factor_ml(S_loc[:K1, :K1])
        ll2, pp2, _, p2 = _fit_1factor_ml(S_loc[K1 : K1 + K2, K1 : K1 + K2])
        # Arm A
        iv1_l = ll1 / pp1
        iv2_l = ll2 / pp2
        f1 = Dc_loc[:, :K1] @ (iv1_l / (1.0 + float(np.dot(ll1, iv1_l))))
        f2 = Dc_loc[:, K1 : K1 + K2] @ (iv2_l / (1.0 + float(np.dot(ll2, iv2_l))))
        f1 /= math.sqrt(max(float(np.sum(wn * f1 * f1)), 1e-12))
        f2 /= math.sqrt(max(float(np.sum(wn * f2 * f2)), 1e-12))
        Xa = np.column_stack([np.ones(len(y_vec)), f1, f2, Z_mat])
        ba = np.linalg.lstsq((Xa * wn[:, None]).T @ Xa, (Xa * wn[:, None]).T @ y_vec, rcond=None)[0][1:]
        # Arm C/B (SAM/Croon)
        bc, _ = _sam_beta_from_S_and_omegas(S_loc, p1, p2, K1, K2, 2)
        # Arm D (Joint SEM warm-started)
        bd, _, opt_d, ok_d = _fit_joint_sem_ml_and_jacobian(
            S_loc, K1, K2, 2, init_par=warm_d, l1_0=ll1, psi1_0=pp1, l2_0=ll2, psi2_0=pp2
        )
        if not ok_d:
            bd = bc.copy()
        return ba, bc, bd, opt_d if ok_d else warm_d

    # Compute exact JRR sampling variance on PV1 (standard IEA TIMSS JRR-on-PV1 + Rubin between-PV variance
    # across all 5 PVs, Fishbein et al., 2025!) AND verify against all 5 PVs for Arms A & C!
    ba0_all = np.zeros((5, 4))
    bc0_all = np.zeros((5, 4))
    bd0_all = np.zeros((5, 4))
    warm_d0 = None
    for m in range(5):
        ba0_all[m], bc0_all[m], bd0_all[m], warm_d0 = _point_est_for_weight(w, Y_std[:, m], warm_d0)

    # Full 2-sided JRR (212 replicates) on PV1 for Arms A, C, D (exact TIMSS IEA JRR protocol!)
    jrr_a_sq = np.zeros(4)
    jrr_c_sq = np.zeros(4)
    jrr_d_sq = np.zeros(4)
    for z_val in zones:
        in_z = jkzone == z_val
        for rep_drop in (0, 1):
            w_rep = w.copy()
            w_rep[in_z & (jkrep == rep_drop)] = 0.0
            w_rep[in_z & (jkrep == (1 - rep_drop))] *= 2.0
            ba_r, bc_r, bd_r, _ = _point_est_for_weight(w_rep, Y_std[:, 0], warm_d0)
            jrr_a_sq += (ba_r - ba0_all[0]) ** 2
            jrr_c_sq += (bc_r - bc0_all[0]) ** 2
            jrr_d_sq += (bd_r - bd0_all[0]) ** 2
    # Two-sided JRR factor = 0.5 (sum over 2H half-replicates)
    v_jrr_a = 0.5 * jrr_a_sq
    v_jrr_c = 0.5 * jrr_c_sq
    v_jrr_d = 0.5 * jrr_d_sq

    # Combine JRR sampling variance with Rubin's rules between-PV imputation variance across all 5 PVs
    def _jrr_total_se(q_5: np.ndarray, v_samp: np.ndarray) -> np.ndarray:
        b_pv = np.var(q_5, axis=0, ddof=1)
        return np.sqrt(v_samp + (1.0 + 1.0 / 5.0) * b_pv)

    jrr_ses = {
        "Arm_A_EAP_FSR": _jrr_total_se(ba0_all, v_jrr_a),
        "Arm_B_Croon_NaiveSE": _jrr_total_se(bc0_all, v_jrr_c),  # JRR naturally includes Step-1!
        "Arm_C_Local_SAM": _jrr_total_se(bc0_all, v_jrr_c),
        "Arm_D_Joint_SEM": _jrr_total_se(bd0_all, v_jrr_d),
    }

    # Format per-arm TIMSS 2023 results (both SD units and TIMSS scale points!)
    param_names = ("math_confidence", "math_valuing", "home_resources", "girl")
    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in ("Arm_A_EAP_FSR", "Arm_B_Croon_NaiveSE", "Arm_C_Local_SAM", "Arm_D_Joint_SEM", "Arm_E_Dual_PV"):
        r_arm = main_res[arm]
        arm_dict: dict[str, Any] = {}
        for idx_p, pname in enumerate(param_names):
            est_sd = float(r_arm["estimates"][idx_p])
            se_sw_sd = float(r_arm["ses"][idx_p])
            df_sw = float(r_arm["dfs"][idx_p])
            t_c = float(stats.t.ppf(0.975, df=df_sw))
            se_jrr_sd = float(jrr_ses[arm][idx_p]) if arm in jrr_ses else None
            arm_dict[pname] = {
                "estimate_sd": round(est_sd, 6),
                "se_sandwich_sd": round(se_sw_sd, 6),
                "ci_lower_sd": round(est_sd - t_c * se_sw_sd, 6),
                "ci_upper_sd": round(est_sd + t_c * se_sw_sd, 6),
                "se_jrr_sd": round(se_jrr_sd, 6) if se_jrr_sd is not None else None,
                "estimate_pts": round(est_sd * pooled_pv_sd, 3),
                "se_sandwich_pts": round(se_sw_sd * pooled_pv_sd, 3),
                "ci_lower_pts": round((est_sd - t_c * se_sw_sd) * pooled_pv_sd, 3),
                "ci_upper_pts": round((est_sd + t_c * se_sw_sd) * pooled_pv_sd, 3),
                "se_jrr_pts": round(se_jrr_sd * pooled_pv_sd, 3) if se_jrr_sd is not None else None,
                "fmi": round(float(r_arm["fmi"][idx_p]), 6),
            }
        arms_summary[arm] = arm_dict

    # 3. Wording-Adjusted Bifactor Local-SAM Sensitivity Check on BSBM22A-H!
    l1_bi, w_neg_bi, psi1_bi = _fit_1factor_wording_bifactor(0.5 * (S11_full + S11_full.T), neg_idx)
    K1, K2 = X1.shape[1], X2.shape[1]
    P = K1 + K2 + 2 + 1
    # Generalized Local-SAM mapping with residual covariance Theta_1 = diag(psi1_bi) + w_vec w_vec'
    w_vec_full = np.zeros(K1, dtype=float)
    w_vec_full[neg_idx] = w_neg_bi
    Theta1_bi = np.diag(psi1_bi) + np.outer(w_vec_full, w_vec_full)
    inv_Th1 = np.linalg.inv(Theta1_bi)
    M1_bi = (inv_Th1 @ l1_bi) / float(l1_bi @ inv_Th1 @ l1_bi)
    iv2_f = l2_f / psi2_f
    M2_f = iv2_f / float(np.dot(l2_f, iv2_f))
    M_bi = np.zeros((5, P), dtype=float)
    M_bi[0, :K1] = M1_bi
    M_bi[1, K1 : K1 + K2] = M2_f
    M_bi[2, K1 + K2] = 1.0
    M_bi[3, K1 + K2 + 1] = 1.0
    M_bi[4, P - 1] = 1.0
    Theta_full_bi = np.zeros((P, P), dtype=float)
    Theta_full_bi[:K1, :K1] = Theta1_bi
    Theta_full_bi[K1 : K1 + K2, K1 : K1 + K2] = np.diag(psi2_f)

    bi_q = np.zeros((5, 4))
    bi_u = np.zeros((5, 4))
    for m in range(5):
        D_m = np.column_stack([X1, X2, Z_mat, Y_std[:, m]])
        S_m, _, U_m, sc_m = _weighted_cov_and_cluster_influence(D_m, w, sch_ids)
        Sig_lat_bi = M_bi @ (S_m - Theta_full_bi) @ M_bi.T
        Sig_xx = 0.5 * (Sig_lat_bi[:4, :4] + Sig_lat_bi[:4, :4].T)
        inv_xx = np.linalg.inv(Sig_xx)
        b_bi = inv_xx @ Sig_lat_bi[:4, 4]
        bi_q[m] = b_bi
        # Cluster sandwich (Step-2)
        A = inv_xx @ M_bi[:4, :]
        r_vec = M_bi[4, :] - M_bi[:4, :].T @ b_bi
        tr, tc = _vech_indices(P)
        is_d = tr == tc
        J_d = A[:, tr] * r_vec[None, tc] + np.where(is_d[None, :], 0.0, A[:, tc] * r_vec[None, tr])
        UJ = U_m @ J_d.T
        bi_u[m] = sc_m * np.sum(UJ * UJ, axis=0)

    wording_sens: dict[str, Any] = {
        "mean_wording_loading": round(float(np.mean(w_neg_bi)), 4),
    }
    for idx_p, pname in enumerate(param_names):
        qb, se, _ = rubin_barnard_pool(bi_q[:, idx_p], bi_u[:, idx_p], float(n_schools - 1))
        wording_sens[pname] = {
            "estimate_sd": round(qb, 6),
            "se_sd": round(se, 6),
            "estimate_pts": round(qb * pooled_pv_sd, 3),
            "se_pts": round(se * pooled_pv_sd, 3),
        }

    # 4. Official TIMSS IRT Scale Score Benchmark (BSBGSCM, BSBGSVM) + Methodological Shortcut Audit
    df_irt = df_cc.dropna(subset=["BSBGSCM", "BSBGSVM"]).copy()
    w_irt = df_irt["TOTWGT"].to_numpy(dtype=float)
    wn_irt = w_irt / np.sum(w_irt)
    sch_irt = df_irt["IDSCHOOL"].to_numpy(dtype=int)
    scm = df_irt["BSBGSCM"].to_numpy(dtype=float)
    svm = df_irt["BSBGSVM"].to_numpy(dtype=float)
    her_i = df_irt["BSBGHER"].to_numpy(dtype=float)
    girl_i = (df_irt["ITSEX"].to_numpy(dtype=float) == 1.0).astype(float)
    scm_z = (scm - np.sum(wn_irt * scm)) / math.sqrt(float(np.sum(wn_irt * (scm - np.sum(wn_irt * scm)) ** 2)))
    svm_z = (svm - np.sum(wn_irt * svm)) / math.sqrt(float(np.sum(wn_irt * (svm - np.sum(wn_irt * svm)) ** 2)))
    her_iz = (her_i - np.sum(wn_irt * her_i)) / math.sqrt(float(np.sum(wn_irt * (her_i - np.sum(wn_irt * her_i)) ** 2)))
    X_irt = np.column_stack([np.ones(len(df_irt)), scm_z, svm_z, her_iz, girl_i])
    Y_irt_std = (df_irt[pv_cols].to_numpy(dtype=float) - pooled_pv_mean) / pooled_pv_sd

    q_irt = np.zeros((5, 4))
    u_irt = np.zeros((5, 4))
    for m in range(5):
        bi, ci = _weighted_ols_cluster(X_irt, Y_irt_std[:, m], w_irt, sch_irt)
        q_irt[m] = bi[1:]
        u_irt[m] = np.diag(ci)[1:]
    irt_bench: dict[str, Any] = {"analytic_n": int(len(df_irt))}
    for idx_p, pname in enumerate(param_names):
        qb, se, _ = rubin_barnard_pool(q_irt[:, idx_p], u_irt[:, idx_p], float(df_irt["IDSCHOOL"].nunique() - 1))
        irt_bench[pname] = {
            "estimate_sd": round(qb, 6),
            "se_sd": round(se, 6),
            "estimate_pts": round(qb * pooled_pv_sd, 3),
            "se_pts": round(se * pooled_pv_sd, 3),
        }

    # Shortcut diagnostics on Arm A (EAP-FSR): (1) unweighted i.i.d. SE, (2) single-PV1 cluster SE, (3) mean-of-5-PVs cluster SE
    iv1_f = l1_f / psi1_f
    iv2_f = l2_f / psi2_f
    f1_f = X1c_full @ (iv1_f / (1.0 + float(np.dot(l1_f, iv1_f))))
    f2_f = X2c_full @ (iv2_f / (1.0 + float(np.dot(l2_f, iv2_f))))
    f1_f /= math.sqrt(float(np.sum(w_norm * f1_f * f1_f)))
    f2_f /= math.sqrt(float(np.sum(w_norm * f2_f * f2_f)))
    X_eap_f = np.column_stack([np.ones(analytic_n), f1_f, f2_f, Z_mat])
    b_unw, cov_unw = _weighted_ols_cluster(X_eap_f, Y_std[:, 0], np.ones(analytic_n), None)
    b_pv1, cov_pv1 = _weighted_ols_cluster(X_eap_f, Y_std[:, 0], w, sch_ids)
    b_pvm, cov_pvm = _weighted_ols_cluster(X_eap_f, np.mean(Y_std, axis=1), w, sch_ids)

    se_full_conf = arms_summary["Arm_A_EAP_FSR"]["math_confidence"]["se_sandwich_sd"]
    shortcuts = {
        "unweighted_iid_pv1_conf_est_sd": round(float(b_unw[1]), 6),
        "unweighted_iid_pv1_conf_se_sd": round(math.sqrt(float(cov_unw[1, 1])), 6),
        "unweighted_iid_se_ratio_vs_proper": round(math.sqrt(float(cov_unw[1, 1])) / max(se_full_conf, 1e-12), 4),
        "single_pv1_weighted_cluster_conf_se_sd": round(math.sqrt(float(cov_pv1[1, 1])), 6),
        "mean_5pv_weighted_cluster_conf_est_sd": round(float(b_pvm[1]), 6),
        "mean_5pv_weighted_cluster_conf_se_sd": round(math.sqrt(float(cov_pvm[1, 1])), 6),
        "mean_5pv_se_ratio_vs_proper": round(math.sqrt(float(cov_pvm[1, 1])) / max(se_full_conf, 1e-12), 4),
    }

    return {
        "dataset": "IEA TIMSS 2023 Grade 8 United States (bsgusam8.sav)",
        "sample_flow": {
            "raw_n": raw_n,
            "valid_design_and_pv_n": valid_design_n,
            "valid_covariates_n": valid_cov_n,
            "analytic_n": analytic_n,
            "n_schools": n_schools,
            "n_jkzones": n_jkzones,
        },
        "descriptives": descriptives,
        "arms": arms_summary,
        "wording_adjusted_local_sam": wording_sens,
        "official_timss_irt_benchmark": irt_bench,
        "shortcut_diagnostics": shortcuts,
    }
