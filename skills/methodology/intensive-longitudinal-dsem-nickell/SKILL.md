---
name: intensive-longitudinal-dsem-nickell
layer: methodology
description: Within-person AR(1) person-mean centering, Nickell finite-T bias correction, and intermittent-missingness handling in intensive longitudinal EMA panels.
trigger_keywords:
  - ema
  - nickell
  - autoregressive
  - ar1
  - dsem
  - longitudinal
  - centering
  - within-person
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

# Intensive Longitudinal / Dynamic EMA Autoregressive Modeling

1. **Short-$T$ Nickell Bias & Centering Trade-Offs:** In hierarchical $\text{AR}(1)$ models $Y_{it} = \mu_i + \phi_w (Y_{i,t-1} - \mu_i) + \varepsilon_{it}$ with random intercepts $\mu_i \sim \mathcal{N}(\mu_0, \tau_0^2)$:
   - Uncentered pooled $\text{AR}(1)$ confounds within-person carryover $\phi_w$ with between-person trait variance $\tau_0^2 > 0$ (converging to a higher pseudo-true slope).
   - Naive person-mean-centered OLS suffers negative finite-$T$ Nickell bias of order $-(1 + \phi_w)/(T - 1)$ in short panels ($T \le 15$).
   - Analytical Nickell-bias-corrected or restricted-likelihood dynamic estimators reduce finite-$T$ bias at the cost of modest variance inflation when $T$ is very small or intermittent beep missingness reduces contiguous lag pairs.
2. **Contiguous Lag Construction Under Missing Beeps:** Construct lagged pairs $(Y_{i,t-1}, Y_{it})$ strictly across adjacent observed time occasions ($t - t_{\text{prev}} = 1$) rather than bridging multi-beep gaps as unit-lag transitions, and use person-clustered sandwich SEs scaled by $t_{J-1}$ degrees of freedom.
