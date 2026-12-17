# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - [B4] Owner-approved M5 6-domain benchmark execution

## Candidate contribution
Provides a controlled, neutral benchmark of split conformal prediction (SCP), Mondrian subgroup conformal prediction (MCP), and cluster-weighted hierarchical conformal prediction (CW-HCP) for prediction intervals targeting unseen-cluster marginal and subgroup coverage. The study isolates the effects of heteroskedasticity and cluster-size imbalance, quantifies coverage–width trade-offs, and delivers practical guidance for behavioral and educational researchers using clustered public-use data such as ELS:2002.

**Estimand:** For a new observation from an unseen cluster, the marginal coverage probability P(Y in C(X) | new cluster) and subgroup-conditional coverage probabilities P(Y in C(X) | new cluster, subgroup=g), evaluated at nominal level 1-alpha.

## Assumptions
- Hierarchical exchangeability of clusters and observations within clusters (or explicit relaxation via cluster-weighted calibration).
- Calibration and test clusters are drawn from the same superpopulation of clusters.
- Subgroup labels are observed for calibration and test units.
- Base regression model is fit on a proper training split and held fixed during conformal calibration.

## Evidence that current methods fail
Existing work shows marginal conformal validity does not imply subgroup reliability (Rafe & Das (2026, arXiv.org)), standard HCP assumes hierarchical exchangeability and does not address cluster-size imbalance or heteroskedasticity (Lee et al. (2023, arXiv preprint), Mallick et al. (2026)), and Mondrian methods can be unstable with many small subgroups (Ding et al. (2023, Neural Information Processing Systems), Ding et al. (2023, arXiv preprint)). No neutral head-to-head comparison under simultaneous heteroskedasticity and cluster-size imbalance on a behavioral multilevel dataset has been reported.

## Nearest neighbours (what each leaves open)
- **Rafe & Das (2026, arXiv.org) — Socio-Conformal Calibration in Complex Survey Data: Marginal Validity Is Not Enough for Subgroup Reliability** - Compares split, Mondrian, and regularized Mondrian conformal prediction for subgroup reliability in complex survey data.
  - leaves open: Does not evaluate cluster-weighted hierarchical conformal prediction for unseen clusters, nor isolate heteroskedasticity and cluster-size imbalance in a factorial design.
  - doi:10.48550/arXiv.2605.05562
- **Lee et al. (2023, arXiv preprint) — Distribution-free inference with hierarchical data** - Develops distribution-free inference and conformal prediction under hierarchical exchangeability for grouped data.
  - leaves open: Does not provide a neutral empirical comparison with Mondrian subgroup methods under cluster-size imbalance and heteroskedasticity.
  - arXiv:2306.06342v4
- **Mallick et al. (2026) — Generalized Hierarchical Conformal Prediction** - Generalizes hierarchical conformal prediction to settings with partial observations from the target group.
  - leaves open: Focuses on leveraging within-group observations rather than comparing unseen-cluster marginal and subgroup coverage across SCP, MCP, and CW-HCP.
  - arXiv:2608.15500
- **Ding et al. (2023, Neural Information Processing Systems) — Class-Conditional Conformal Prediction With Many Classes** - Proposes class-conditional conformal prediction with many classes and discusses small-class instability.
  - leaves open: Classification-focused; does not address regression intervals, cluster-level hierarchy, or cluster-size imbalance.
  - doi:10.48550/arXiv.2306.09335
- **Gibbs et al. (2023, arXiv preprint) — Conformal Prediction With Conditional Guarantees** - Bridges marginal and conditional coverage with finite-sample conditional guarantees for pre-specified subgroups.
  - leaves open: Does not compare practical hierarchical conformal variants for unseen clusters under heteroskedasticity and imbalanced cluster sizes.
  - arXiv:2305.12616v4

## What the study would show
- Simulation: Under strong heteroskedasticity and severe cluster-size imbalance, SCP will maintain marginal coverage but show subgroup undercoverage; MCP will improve subgroup coverage but produce unstable or overly wide intervals for small subgroups; CW-HCP will better balance marginal and subgroup coverage with moderate width inflation. The advantage of CW-HCP will shrink under homoskedasticity and balanced cluster sizes.
- Real data: On ELS:2002 with school clusters and student subgroups, SCP will show acceptable overall coverage but variable subgroup coverage across schools and demographic groups; MCP will improve subgroup coverage at the cost of wider intervals for small subgroups; CW-HCP will provide more stable unseen-school coverage with moderate interval width increases.

## Success criteria
- CW-HCP achieves nominal marginal coverage for unseen clusters within Monte Carlo error across most factorial cells.
- CW-HCP reduces worst-case subgroup coverage gap relative to SCP by at least 30% under strong heteroskedasticity and severe cluster-size imbalance.
- Interval width inflation of CW-HCP relative to SCP remains below 25% in balanced, homoskedastic settings.
- Results are reproducible on ELS:2002 with a documented cluster/subgroup split protocol.

## Kill criteria
- CW-HCP fails to maintain nominal unseen-cluster marginal coverage in more than 20% of factorial cells.
- CW-HCP produces interval widths more than 50% wider than SCP without meaningful subgroup coverage gains.
- MCP dominates CW-HCP on both coverage and width across all realistic settings.
- Real-data results contradict simulation rankings in a way that undermines practical guidance.

## When the new method should NOT win
- When clusters are balanced in size and residuals are homoskedastic, SCP is simpler and nearly as good.
- When the number of subgroups is very large and subgroup sample sizes are tiny, regularized Mondrian or pooled methods may outperform CW-HCP.
- When the target is purely marginal coverage for a random observation and subgroup reliability is not required, SCP is preferable for simplicity.
