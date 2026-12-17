"""Tests for QMARS v10.0.0 Milestone M1: Clinical & Tier-1 Dataset Contracts + CRAN Reference Adapters."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qmars.empirical_design import load_dataset_schema_without_peeking
from src.research.empirical_illustration import (
    format_dataset_contract_prompt_block,
    validate_empirical_code_against_dataset_contract,
)
from src.research.live_scan import (
    discover_local_datasets,
    filter_datasets_for_venue,
    select_default_dataset_for_venue,
    validate_venue_dataset_compatibility,
)
from src.research.reference_packages import (
    detect_available_reference_packages,
    ref_cran_lavaan_sam_croon,
    ref_cran_lme4_cr2,
    ref_cran_mice_pool,
    ref_cran_survey_glm,
    ref_cran_survival_cox,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_TIER1_DATASETS = (
    "timss_2023",
    "project_star",
    "leiden_covid19_ema",
    "ess_round_6_2012",
    "nhanes_clinical_survey",
    "pbc_clinical_trial",
    "colon_clinical_trial",
)


def test_all_v10_tier1_dataset_contracts_are_pure_ascii_and_load_without_peeking() -> None:
    ds_dir = REPO_ROOT / "data_registry" / "datasets"
    for stem in NEW_TIER1_DATASETS:
        yp = ds_dir / f"{stem}.yaml"
        assert yp.is_file(), f"Missing Tier-1 dataset contract {yp}"
        # Enforce strict 7-bit ASCII registry rule
        yp.read_bytes().decode("ascii")
        schema = load_dataset_schema_without_peeking(stem, repo_root=REPO_ROOT)
        assert schema["raw_data_peeked"] is False
        assert len(schema["outcomes"]) >= 1
        assert len(schema["common_pitfalls"]) >= 1


def test_venue_domain_compatibility_blocks_ess_political_trust_for_biostatistics() -> None:
    ok_ess_sim, reason = validate_venue_dataset_compatibility("STATISTICS_IN_MEDICINE", "ESS_Round_6_2012", REPO_ROOT)
    assert not ok_ess_sim
    assert "disallowed" in reason.lower() or "do not overlap" in reason.lower()

    ok_nhanes_sim, _ = validate_venue_dataset_compatibility("STATISTICS_IN_MEDICINE", "nhanes_clinical_survey", REPO_ROOT)
    assert ok_nhanes_sim
    ok_pbc_sim, _ = validate_venue_dataset_compatibility("STATISTICS_IN_MEDICINE", "pbc_clinical_trial", REPO_ROOT)
    assert ok_pbc_sim

    all_ds = discover_local_datasets(REPO_ROOT)
    sim_ds = filter_datasets_for_venue(all_ds, "STATISTICS_IN_MEDICINE", REPO_ROOT)
    sim_ids = {d.dataset_id for d in sim_ds}
    assert "ESS_Round_6_2012" not in sim_ids
    assert "hsls09_public" not in sim_ids
    assert {"nhanes_clinical_survey", "pbc_clinical_trial", "colon_clinical_trial"} <= sim_ids

    default_sim = select_default_dataset_for_venue("STATISTICS_IN_MEDICINE", all_ds, REPO_ROOT)
    assert default_sim in {"nhanes_clinical_survey", "pbc_clinical_trial", "colon_clinical_trial"}


def test_dataset_contract_ast_guards_block_timss_pv_averaging_and_leiden_mixed_valence_mean() -> None:
    timss_prompt = format_dataset_contract_prompt_block("TIMSS_2023", REPO_ROOT)
    assert "NEVER pre-average plausible values" in timss_prompt
    bad_timss_code = "y = df[['BSMMAT01', 'BSMMAT02', 'BSMMAT03', 'BSMMAT04', 'BSMMAT05']].mean(axis=1)"
    assert validate_empirical_code_against_dataset_contract(bad_timss_code, "TIMSS_2023", REPO_ROOT)

    leiden_prompt = format_dataset_contract_prompt_block("Leiden_COVID19_EMA", REPO_ROOT)
    assert "VALENCE RULE" in leiden_prompt
    bad_leiden_code = "df['mean_Q1_to_Q18'] = df[q_cols].mean(axis=1)"
    assert validate_empirical_code_against_dataset_contract(bad_leiden_code, "Leiden_COVID19_EMA", REPO_ROOT)


def test_cran_reference_packages_installed_and_adapters_match_ground_truth() -> None:
    cat = detect_available_reference_packages(force_refresh=True)
    assert cat["r_runtime_available"] is True
    for pkg in ("lavaan", "mirt", "lme4", "sandwich", "clubSandwich", "mice", "survey", "semTools", "survival"):
        assert cat["cran_packages"][pkg]["available"] is True, f"CRAN package {pkg} must be installed"

    rng = np.random.default_rng(20261217)

    # 1. Test survey::svyglm complex survey adapter
    n_s = 400
    df_svy = pd.DataFrame(
        {
            "strata": np.repeat(np.arange(1, 5), n_s // 4),
            "psu": np.tile(np.repeat([1, 2], n_s // 8), 4),
            "wt": rng.uniform(0.5, 2.5, size=n_s),
            "x": rng.normal(0.0, 1.0, size=n_s),
        }
    )
    df_svy["y"] = 1.5 + 0.8 * df_svy["x"] + rng.normal(0.0, 0.5, size=n_s)
    res_svy = ref_cran_survey_glm(
        df_svy,
        outcome_col="y",
        predictor_cols=["x"],
        psu_col="psu",
        strata_col="strata",
        weight_col="wt",
    )
    assert res_svy["engine"] == "CRAN:survey::svyglm"
    assert abs(res_svy["params"]["x"] - 0.8) < 0.15
    assert res_svy["bse"]["x"] > 0.0

    # 2. Test lme4::lmer + clubSandwich CR2 adapter
    g_ids = np.repeat(np.arange(1, 26), 16)
    u_g = rng.normal(0.0, 0.4, size=25)[g_ids - 1]
    x_ml = rng.normal(0.0, 1.0, size=len(g_ids))
    df_ml = pd.DataFrame({"cluster": g_ids, "x": x_ml, "y": 2.0 + 0.6 * x_ml + u_g + rng.normal(0.0, 0.6, size=len(g_ids))})
    res_cr2 = ref_cran_lme4_cr2(df_ml, outcome_col="y", predictor_cols=["x"], cluster_col="cluster")
    assert "clubSandwich::CR2" in res_cr2["engine"]
    assert abs(res_cr2["params"]["x"] - 0.6) < 0.15
    assert res_cr2["df_satt"]["x"] > 5.0

    # 3. Test mice::mice + pool adapter
    df_mis = df_ml[["x", "y"]].copy()
    df_mis.loc[rng.choice(len(df_mis), size=35, replace=False), "x"] = np.nan
    res_mice = ref_cran_mice_pool(df_mis, outcome_col="y", predictor_cols=["x"], m=5, maxit=3)
    assert res_mice["engine"] == "CRAN:mice::mice+pool"
    assert abs(res_mice["params"]["x"] - 0.6) < 0.20

    # 4. Test lavaan::sam Local-SAM / Croon bias-corrected latent slope adapter
    eta_x = rng.normal(0.0, 1.0, size=500)
    eta_y = 0.45 * eta_x + rng.normal(0.0, 0.7, size=500)
    sem_cols = {}
    for k in range(1, 5):
        sem_cols[f"x{k}"] = 0.8 * eta_x + rng.normal(0.0, 0.6, size=500)
        sem_cols[f"y{k}"] = 0.8 * eta_y + rng.normal(0.0, 0.6, size=500)
    res_sam = ref_cran_lavaan_sam_croon(pd.DataFrame(sem_cols), x_items=["x1", "x2", "x3", "x4"], y_items=["y1", "y2", "y3", "y4"])
    assert res_sam["engine"] == "CRAN:lavaan::sam(local)"
    assert abs(res_sam["slope_estimate"] - 0.45) < 0.12

    # 5. Test survival::coxph clinical time-to-event adapter
    trt = rng.integers(0, 2, size=300)
    rate = np.exp(-0.7 * trt)
    t_event = rng.exponential(scale=1.0 / rate)
    t_cens = rng.exponential(scale=2.5, size=300)
    df_surv = pd.DataFrame(
        {
            "time": np.minimum(t_event, t_cens),
            "status": (t_event <= t_cens).astype(int),
            "trt": trt,
        }
    )
    res_cox = ref_cran_survival_cox(df_surv, time_col="time", status_col="status", predictor_cols=["trt"])
    assert res_cox["engine"] == "CRAN:survival::coxph"
    assert res_cox["log_hr"]["trt"] < -0.2
