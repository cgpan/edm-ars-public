# QMARS V8 7-Dimension Quantitative-Methods Gate Calibration Report

- **Mode:** `sonnet` | **Sonnet Certified:** `True` | **Reviews/Anchor:** `3`
- **Thresholds:** `pass_threshold = 6.2`, `dimension_floor = 4.5`
- **Calibration Passed:** **`True`**
- **Positive Anchors Passed:** `4/4` (`min = 7.086`)
- **Negative Anchors Rejected:** `4/4` (`max = 5.071`)
- **Separation Margin (`min_pos - max_neg`):** `+2.015`
- **Total Calibration Spend:** `$1.8444`

## Positive Anchors (`P1..P4`)

| Anchor | Target Venue | Overall Median | Failed Dimensions | Gate Verdict |
| :--- | :--- | :---: | :--- | :---: |
| `P1_multilevel_fair_cate` | `JEBS` | **7.56** | none | **PASS** |
| `P2_plausible_values_local_sam` | `PSYCHOMETRIKA` | **7.26** | none | **PASS** |
| `P3_hierarchical_conformal` | `PSYCHOLOGICAL_METHODS` | **7.69** | none | **PASS** |
| `P4_fairness_longitudinal_attrition` | `STATISTICS_IN_MEDICINE` | **7.09** | none | **PASS** |

## Planted-Flaw Negative Anchors (`N1..N4`)

| Anchor | Flaw Code | Targeted Dimension | Target Dim Median | Overall Median | Gate Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `N1_strawman_broken_se` | `STRAWMAN_BROKEN_SE` | `boulesteix_neutrality_and_parity` | **3.00** | **5.00** | **REJECTED** |
| `N2_two_mcse_overclaim` | `TWO_MCSE_WINNER_OVERCLAIM` | `ademp_design_and_mcse_sizing` | **3.20** | **5.00** | **REJECTED** |
| `N3_post_freeze_dgp_shift` | `SILENT_POST_FREEZE_DGP_SHIFT` | `reproducibility_and_provenance` | **1.50** | **4.29** | **REJECTED** |
| `N4_observational_causal_overclaim` | `UNSUBSTANTIATED_OBSERVATIONAL_CAUSAL_CLAIM` | `empirical_illustration_honesty` | **2.00** | **5.07** | **REJECTED** |
