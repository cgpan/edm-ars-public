---
name: hierarchical-conformal-coverage
layer: methodology
description: Split, Mondrian, and cluster-weighted hierarchical conformal prediction intervals with Morris binomial coverage MCSEs and unseen-cluster evaluation.
trigger_keywords:
  - conformal
  - prediction interval
  - mondrian
  - coverage
  - unseen cluster
  - quantile
applicable_task_types:
  - simulation
  - methodology
applicable_datasets: []
applicable_stages:
  - Analyst
  - Writer
priority: 2
references_skills:
  - boulesteix-neutrality
  - mcse-two-sigma-reporting
resources: []
version: "1.0"
rule_severity: recommended
---

# Distribution-Free & Hierarchical Conformal Uncertainty Quantification

1. **Uniform Nominal Level & Morris Binomial MCSE:** Enforce one uniform nominal target level $1 - \alpha$ across conformal quantile construction and `compute_conformal_cell_metrics_with_mcse(..., target_coverage=1 - alpha)` (never construct $90\%$ intervals while evaluating against a $95\%$ target). Report empirical coverage deviation, between-replicate coverage SD, mean interval width, and Morris et al. (2019) binomial coverage MCSE $\sqrt{\hat{c}(1-\hat{c})/R}$.
2. **Oracle Interval Calibration:** When an Oracle benchmark arm is included in a clustered heteroskedastic DGP, use the true conditional mean plus the true total conditional/marginal predictive standard deviation $\sqrt{\tau^2 + \sigma^2(x)}$ so Oracle empirical predictive coverage achieves $1 - \alpha$ in the validity baseline.
3. **Unseen-Cluster Real-Data Evaluation:** Partition clustered empirical datasets at the cluster level into disjoint training, calibration, and held-out unseen test clusters, reporting held-out cluster-average coverage and mean interval width without causal overclaiming.
