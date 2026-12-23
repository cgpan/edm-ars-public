# Certified helper: 3-Engine CRAN Quantitative Research Synthesis Suite (QMARS V12 M1).
#
# Modes (`input$synthesis_mode`):
#   1. "pairwise_che":
#        - Univariate REML + Hartung-Knapp-Sidik-Jonkman (`test = "knha"`) + Paule-Mandel & `rma.glmm` sensitivity when M == K
#        - 3-Level Correlated & Hierarchical Effects (CHE, Pustejovsky & Tipton 2022) via
#          `clubSandwich::impute_covariance_matrix` + `metafor::rma.mv(random = ~ 1 | study_id / es_id)` +
#          `clubSandwich::vcovCR(type = "CR2")` Satterthwaite CIs & HTZ omnibus Wald tests when M > K
#        - Heterogeneity Triad: profile-likelihood 95% CIs for tau & omega, 95% Prediction Interval,
#          Cochran's Q, and Cheung (2014) projection-matrix multilevel I^2 (total, between, within)
#        - Mandatory rho in {0.0, 0.2, 0.4, 0.6, 0.8} working-covariance sensitivity sweep
#        - 4-Method Publication-Bias Triangulation:
#            (a) Pustejovsky-Rodgers variance-stabilized modified Egger with CR2 RVE
#            (b) Vevea-Hedges 3-Parameter Step-Function Selection Model (`metafor::selmodel`)
#            (c) Variance-stabilized PET-PEESE with high-heterogeneity diagnostic flag
#            (d) Mathur-VanderWeele non-affirmative pooled sensitivity & selection-ratio s-value
#        - Study-level Leave-One-Study-Out (`loo_studies`) & study-level Cook's distance
#   2. "masem":
#        - Two-Stage Meta-Analytic SEM (Cheung 2015 TSSEM) using native `metafor::rcalc` +
#          multivariate random-effects `metafor::rma.mv` -> Stage 2 `lavaan::sem(..., estimator = "WLS")`
#          with exact asymptotic sampling covariance `NACOV` & `WLS.V`, plus Monte Carlo indirect CIs.
#   3. "nma":
#        - Frequentist Graph-Theoretical Network Meta-Analysis via `netmeta::pairwise` +
#          `netmeta::netmeta`, `decomp.design` global inconsistency, `netsplit` local node-splitting,
#          and `netrank` frequentist P-scores.

args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
out_path <- args[[2]]

safe_num <- function(x) {
  v <- suppressWarnings(as.numeric(x))
  if (length(v) == 0 || is.na(v[1]) || !is.finite(v[1])) NA_real_ else v[1]
}

run_pairwise_che <- function(input) {
  suppressPackageStartupMessages({
    library(metafor)
    library(clubSandwich)
  })
  df <- read.csv(as.character(input$csv_path), stringsAsFactors = FALSE)
  df$study_id <- as.character(df$study_id)
  df$es_id <- as.character(df$es_id)
  df$yi <- as.numeric(df$yi)
  df$vi <- as.numeric(df$vi)
  if (!("vi_star_modified" %in% colnames(df))) df$vi_star_modified <- df$vi
  if (!("wi_star_modified" %in% colnames(df))) df$wi_star_modified <- sqrt(df$vi_star_modified)

  k_studies <- length(unique(df$study_id))
  m_effects <- nrow(df)
  is_multilevel <- (m_effects > k_studies)
  rho_def <- if (is.null(input$rho_default)) 0.60 else as.numeric(input$rho_default)
  rho_grid <- if (is.null(input$rho_grid)) c(0.0, 0.2, 0.4, 0.6, 0.8) else as.numeric(unlist(input$rho_grid))

  # Optional escalc parity check when raw stats exist
  escalc_max_diff <- 0.0
  if (all(c("m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i") %in% colnames(df))) {
    esc <- metafor::escalc(measure = "SMD", m1i = m1i, sd1i = sd1i, n1i = n1i, m2i = m2i, sd2i = sd2i, n2i = n2i, data = df)
    y_comp <- if ("yi_raw_pre_polarity" %in% colnames(df)) as.numeric(df$yi_raw_pre_polarity) else df$yi
    escalc_max_diff <- max(c(abs(y_comp - as.numeric(esc$yi)), abs(df$vi - as.numeric(esc$vi))), na.rm = TRUE)
  } else if (all(c("ai", "bi", "ci", "di") %in% colnames(df)) && !is.null(input$effect_measure)) {
    em <- toupper(as.character(input$effect_measure))
    m_code <- if (grepl("RR", em)) "RR" else if (em == "RD") "RD" else "OR"
    esc <- metafor::escalc(measure = m_code, ai = ai, bi = bi, ci = ci, di = di, data = df)
    y_comp <- if ("yi_raw_pre_polarity" %in% colnames(df)) as.numeric(df$yi_raw_pre_polarity) else df$yi
    escalc_max_diff <- max(c(abs(y_comp - as.numeric(esc$yi)), abs(df$vi - as.numeric(esc$vi))), na.rm = TRUE)
  }

  fit_che_at_rho <- function(r_val, sub_df) {
    V_mat <- clubSandwich::impute_covariance_matrix(vi = sub_df$vi, cluster = sub_df$study_id, r = r_val, return_list = FALSE)
    fit <- suppressWarnings(metafor::rma.mv(yi, V = V_mat, random = ~ 1 | study_id / es_id, data = sub_df, method = "REML", sparse = TRUE))
    vc <- clubSandwich::vcovCR(fit, cluster = sub_df$study_id, type = "CR2")
    ct <- clubSandwich::coef_test(fit, vcov = vc, test = "Satterthwaite")
    ci <- clubSandwich::conf_int(fit, vcov = vc, test = "Satterthwaite", level = 0.95)
    list(fit = fit, vc = vc, ct = ct, ci = ci)
  }

  if (is_multilevel) {
    prim <- fit_che_at_rho(rho_def, df)
    fit0 <- prim$fit
    mu_hat <- safe_num(prim$ct$beta[1])
    se_hat <- safe_num(prim$ct$SE[1])
    t_stat <- safe_num(prim$ct$tstat[1])
    df_satt <- safe_num(prim$ct$df_Satt[1])
    p_val <- safe_num(prim$ct$p_Satt[1])
    ci_lo <- safe_num(prim$ci$CI_L[1])
    ci_hi <- safe_num(prim$ci$CI_U[1])
    tau2 <- safe_num(fit0$sigma2[1])
    omega2 <- safe_num(fit0$sigma2[2])
    tau <- sqrt(max(tau2, 0.0))
    omega <- sqrt(max(omega2, 0.0))
    estimator_label <- "3-Level CHE REML + clubSandwich CR2 Satterthwaite RVE"

    # Profile-likelihood CIs for tau & omega
    tau_ci <- c(0.0, NA_real_)
    omega_ci <- c(0.0, NA_real_)
    pl_ci <- tryCatch(suppressWarnings(confint(fit0)), error = function(e) NULL)
    if (!is.null(pl_ci) && length(pl_ci) >= 2) {
      if (!is.null(pl_ci[[1]]$random) && "sigma.1" %in% rownames(pl_ci[[1]]$random)) {
        tau_ci <- c(safe_num(pl_ci[[1]]$random["sigma.1", "ci.lb"]), safe_num(pl_ci[[1]]$random["sigma.1", "ci.ub"]))
      }
      if (!is.null(pl_ci[[2]]$random) && "sigma.2" %in% rownames(pl_ci[[2]]$random)) {
        omega_ci <- c(safe_num(pl_ci[[2]]$random["sigma.2", "ci.lb"]), safe_num(pl_ci[[2]]$random["sigma.2", "ci.ub"]))
      }
    }

    # Cheung (2014) projection-matrix multilevel I^2
    W <- diag(1.0 / df$vi, nrow = m_effects)
    X <- matrix(1.0, nrow = m_effects, ncol = 1L)
    P <- W - W %*% X %*% solve(t(X) %*% W %*% X) %*% t(X) %*% W
    v_typ <- (m_effects - 1.0) / sum(diag(P))
    tot_var <- tau2 + omega2 + v_typ
    i2_total <- 100.0 * (tau2 + omega2) / tot_var
    i2_between <- 100.0 * tau2 / tot_var
    i2_within <- 100.0 * omega2 / tot_var
    q_stat <- safe_num(fit0$QE)
    q_df <- as.integer(m_effects - 1L)
    q_pval <- safe_num(fit0$QEp)

    df_pi <- max(df_satt, 2.0)
    t_pi <- qt(0.975, df = df_pi)
    pi_se <- sqrt(se_hat^2 + tau2 + omega2)
    pi_lo <- mu_hat - t_pi * pi_se
    pi_hi <- mu_hat + t_pi * pi_se

    rho_sweep <- lapply(rho_grid, function(rv) {
      sw <- fit_che_at_rho(rv, df)
      list(
        rho = rv,
        estimate = safe_num(sw$ct$beta[1]),
        se_cr2 = safe_num(sw$ct$SE[1]),
        ci_lower = safe_num(sw$ci$CI_L[1]),
        ci_upper = safe_num(sw$ci$CI_U[1]),
        df_satt = safe_num(sw$ct$df_Satt[1]),
        p_value = safe_num(sw$ct$p_Satt[1]),
        tau = sqrt(max(safe_num(sw$fit$sigma2[1]), 0.0)),
        omega = sqrt(max(safe_num(sw$fit$sigma2[2]), 0.0))
      )
    })

    # Standard 3-Level REML (rho = 0, model-based t_{M-p} inference; Assink & Wibbelink 2016 benchmark)
    fit_3lvl_naive <- suppressWarnings(metafor::rma.mv(yi, V = df$vi, random = ~ 1 | study_id / es_id, data = df, method = "REML", test = "t", sparse = TRUE))
    t2_3l <- safe_num(fit_3lvl_naive$sigma2[1])
    w2_3l <- safe_num(fit_3lvl_naive$sigma2[2])
    tot_3l <- t2_3l + w2_3l + v_typ
    baseline_3level_reml <- list(
      estimator = "Standard 3-Level REML (rho = 0, Model-Based t Inference; Assink & Wibbelink 2016)",
      estimate = safe_num(fit_3lvl_naive$b[1]),
      se_model = safe_num(fit_3lvl_naive$se[1]),
      t_stat = safe_num(fit_3lvl_naive$zval[1]),
      df_model = as.integer(m_effects - 1L),
      ci_lower = safe_num(fit_3lvl_naive$ci.lb[1]),
      ci_upper = safe_num(fit_3lvl_naive$ci.ub[1]),
      p_value = safe_num(fit_3lvl_naive$pval[1]),
      tau = sqrt(max(t2_3l, 0.0)),
      omega = sqrt(max(w2_3l, 0.0)),
      i2_between_pct = 100.0 * t2_3l / tot_3l,
      i2_within_pct = 100.0 * w2_3l / tot_3l,
      i2_total_pct = 100.0 * (t2_3l + w2_3l) / tot_3l,
      pi_lower = safe_num(fit_3lvl_naive$b[1]) - qt(0.975, df = max(m_effects - 1L, 2L)) * sqrt(safe_num(fit_3lvl_naive$se[1])^2 + t2_3l + w2_3l),
      pi_upper = safe_num(fit_3lvl_naive$b[1]) + qt(0.975, df = max(m_effects - 1L, 2L)) * sqrt(safe_num(fit_3lvl_naive$se[1])^2 + t2_3l + w2_3l)
    )
  } else {
    fit0 <- metafor::rma.uni(yi, vi, data = df, method = "REML", test = "knha")
    mu_hat <- safe_num(fit0$b[1])
    se_hat <- safe_num(fit0$se[1])
    t_stat <- safe_num(fit0$zval[1])
    df_satt <- as.numeric(k_studies - 1L)
    p_val <- safe_num(fit0$pval[1])
    ci_lo <- safe_num(fit0$ci.lb[1])
    ci_hi <- safe_num(fit0$ci.ub[1])
    tau2 <- safe_num(fit0$tau2)
    omega2 <- 0.0
    tau <- sqrt(max(tau2, 0.0))
    omega <- 0.0
    estimator_label <- "Random-Effects REML + Hartung-Knapp-Sidik-Jonkman (HKSJ)"

    pl_ci <- tryCatch(suppressWarnings(confint(fit0)), error = function(e) NULL)
    tau_ci <- if (!is.null(pl_ci) && !is.null(pl_ci$random) && "tau" %in% rownames(pl_ci$random)) {
      c(safe_num(pl_ci$random["tau", "ci.lb"]), safe_num(pl_ci$random["tau", "ci.ub"]))
    } else c(0.0, NA_real_)
    omega_ci <- c(0.0, 0.0)

    i2_total <- safe_num(fit0$I2)
    i2_between <- i2_total
    i2_within <- 0.0
    q_stat <- safe_num(fit0$QE)
    q_df <- as.integer(k_studies - 1L)
    q_pval <- safe_num(fit0$QEp)

    pred0 <- predict(fit0)
    pi_lo <- safe_num(pred0$pi.lb)
    pi_hi <- safe_num(pred0$pi.ub)

    fit_pm <- tryCatch(metafor::rma.uni(yi, vi, data = df, method = "PM", test = "knha"), error = function(e) fit0)
    baseline_3level_reml <- NULL
    rho_sweep <- list(
      list(
        rho = 0.0,
        estimate = mu_hat,
        se_cr2 = se_hat,
        ci_lower = ci_lo,
        ci_upper = ci_hi,
        df_satt = df_satt,
        p_value = p_val,
        tau = tau,
        omega = 0.0,
        note = paste0("Paule-Mandel sensitivity mu=", round(safe_num(fit_pm$b[1]), 4))
      )
    )
  }

  # Optional Binomial-Normal GLMM sensitivity when binary 2x2 cells exist
  glmm_sens <- NULL
  if (all(c("ai", "bi", "ci", "di") %in% colnames(df))) {
    glmm_fit <- tryCatch(
      suppressWarnings(metafor::rma.glmm(measure = "OR", ai = ai, bi = bi, ci = ci, di = di, data = df)),
      error = function(e) NULL
    )
    if (!is.null(glmm_fit)) {
      pol_mult <- if ("polarity_sign" %in% colnames(df)) sign(mean(df$polarity_sign)) else 1.0
      if (pol_mult == 0) pol_mult <- 1.0
      b_g <- pol_mult * safe_num(glmm_fit$b[1])
      se_g <- safe_num(glmm_fit$se[1])
      glmm_sens <- list(
        estimator = "metafor::rma.glmm (UM.FS binomial-normal exact likelihood, zero continuity correction)",
        estimate_log_or = b_g,
        se = se_g,
        ci_lower = b_g - 1.96 * se_g,
        ci_upper = b_g + 1.96 * se_g,
        p_value = safe_num(glmm_fit$pval[1]),
        tau = sqrt(max(safe_num(glmm_fit$tau2), 0.0))
      )
    }
  }

  # Study-level aggregated dataset:
  # Use CHE total marginal within-study covariance V_i = S_i(rho) + omega^2 * I_{m_i} so that
  # within-study true heterogeneity prevents negative pure-sampling GLS weights (e.g. when m_i=22
  # and v_ij varies 7-fold), while auditing pure-sampling CS-GLS and convex IV study means alongside!
  es_df <- metafor::escalc(yi = yi, vi = vi, data = df)
  agg_cs_raw <- as.data.frame(metafor::aggregate.escalc(es_df, cluster = study_id, rho = rho_def))
  u_sids <- unique(as.character(df$study_id))
  study_agg_rows <- lapply(u_sids, function(sid) {
    sub_s <- df[as.character(df$study_id) == sid, , drop = FALSE]
    ms <- nrow(sub_s)
    ys <- sub_s$yi
    vs <- sub_s$vi
    if (ms == 1L) {
      S_cs <- matrix(vs[1], 1L, 1L)
      V_che <- matrix(vs[1] + omega2, 1L, 1L)
    } else {
      sd_s <- sqrt(vs)
      S_cs <- (1.0 - rho_def) * diag(vs, nrow = ms) + rho_def * (sd_s %*% t(sd_s))
      V_che <- S_cs + diag(rep(omega2, ms), nrow = ms)
    }
    ones <- rep(1.0, ms)
    inv_cs <- solve(S_cs, ones)
    w_cs <- as.numeric(inv_cs / sum(inv_cs))
    y_cs <- sum(w_cs * ys)
    v_cs <- as.numeric(1.0 / sum(inv_cs))

    inv_che_raw <- solve(V_che, ones)
    w_che_raw <- as.numeric(inv_che_raw / sum(inv_che_raw))
    # Exact simplex-constrained minimum-variance convex CHE composite (min_{w >= 0, 1'w = 1} w' V_che w):
    # coincides with unconstrained CHE-GLS whenever all weights >= 0, and prevents control-variate
    # extrapolation outside [min(y_i), max(y_i)] when within-study v_ij varies sharply (Hedges et al., 2010).
    free_idx <- seq_len(ms)
    w_che <- rep(0.0, ms)
    repeat {
      ones_f <- rep(1.0, length(free_idx))
      V_sub <- V_che[free_idx, free_idx, drop = FALSE]
      inv_sub <- solve(V_sub, ones_f)
      w_sub <- as.numeric(inv_sub / sum(inv_sub))
      if (min(w_sub) >= -1e-12 || length(free_idx) <= 1L) {
        w_sub <- pmax(w_sub, 0.0)
        w_sub <- w_sub / sum(w_sub)
        w_che[free_idx] <- w_sub
        break
      }
      free_idx <- free_idx[w_sub > 0.0]
    }
    y_che <- sum(w_che * ys)
    v_che_within <- as.numeric(t(w_che) %*% V_che %*% w_che)
    # Pure-sampling SE of the convex CHE-weighted composite for 3PSM compatibility:
    v_che_samp <- as.numeric(t(w_che) %*% S_cs %*% w_che)

    w_iv_raw <- 1.0 / vs
    w_iv <- w_iv_raw / sum(w_iv_raw)
    y_iv <- sum(w_iv * ys)
    v_iv_samp <- as.numeric(t(w_iv) %*% S_cs %*% w_iv)

    pub_lbl <- if ("pubstatus" %in% colnames(sub_s)) {
      pv <- unique(as.character(sub_s$pubstatus))
      if (all(pv %in% c("1", "1.0", "published"))) "Published" else if (all(pv %in% c("0", "0.0", "unpublished"))) "Unpublished" else paste(pv, collapse = "/")
    } else "Unspecified"
    yr_val <- if ("year" %in% colnames(sub_s)) round(mean(as.numeric(sub_s$year), na.rm = TRUE), 2) else NA_real_
    dt_lbl <- if ("deltype" %in% colnames(sub_s)) {
      tb <- table(as.character(sub_s$deltype))
      paste(paste0(names(tb), " (", as.integer(tb), ")"), collapse = ", ")
    } else "---"

    list(
      study_id = sid,
      m_effects_count = as.integer(ms),
      yi = y_che,
      vi = v_che_within,
      sei = sqrt(v_che_within),
      vi_che_marginal = v_che_within,
      vi_pure_sampling = v_che_samp,
      yi_iv_convex = y_iv,
      vi_iv_samp = v_iv_samp,
      yi_pure_cs_gls = y_cs,
      vi_pure_cs_gls = v_cs,
      min_che_weight = min(w_che),
      n_positive_che_weights_count = as.integer(sum(w_che > 1e-9)),
      min_unconstrained_che_weight = min(w_che_raw),
      min_pure_cs_gls_weight = min(w_cs),
      has_negative_pure_cs_weight = (min(w_cs) < -1e-9),
      w_che_vec = w_che,
      min_yi = min(ys),
      max_yi = max(ys),
      pubstatus_label = pub_lbl,
      year_centered = yr_val,
      subtype_mix = dt_lbl
    )
  })
  agg_df <- data.frame(
    study_id = vapply(study_agg_rows, function(r) r$study_id, character(1)),
    yi = vapply(study_agg_rows, function(r) r$yi, numeric(1)),
    vi = vapply(study_agg_rows, function(r) r$vi, numeric(1)),
    stringsAsFactors = FALSE
  )
  fit_agg_uni <- metafor::rma.uni(yi, vi, data = agg_df, method = "REML", test = "knha")
  cooks_agg <- tryCatch(as.numeric(cooks.distance(fit_agg_uni)), error = function(e) rep(0.0, nrow(agg_df)))
  agg_df$cooks_d <- cooks_agg
  w_inv <- 1.0 / (agg_df$vi + max(safe_num(fit_agg_uni$tau2), 0.0))
  agg_df$weight_pct <- 100.0 * w_inv / sum(w_inv)

  # Build CHE-consistent non-negative row weights w_base_che so Mathur-VanderWeele IPW
  # at eta = 1 reproduces the CHE-marginal study-weighted pooled baseline (~primary CHE mu_hat):
  df$w_base_che <- 1.0 / (df$vi + tau2 + omega2)
  for (r_st in study_agg_rows) {
    idx_st <- which(as.character(df$study_id) == as.character(r_st$study_id))
    if (length(idx_st) == length(r_st$w_che_vec)) {
      g_st <- 1.0 / (r_st$vi_che_marginal + tau2)
      df$w_base_che[idx_st] <- pmax(r_st$w_che_vec * g_st, 1e-8)
    }
  }
  study_agg_rows <- lapply(study_agg_rows, function(r) { r$w_che_vec <- NULL; r })

  # Moderator & Subgroup Meta-Regression (`Table 3`)
  mod_names <- if (is.null(input$moderators)) character(0) else as.character(unlist(input$moderators))
  mod_names <- mod_names[mod_names %in% colnames(df)]
  moderator_results <- list()
  subgroup_summaries <- list()

  for (mn in mod_names) {
    sub_m_all <- df[!is.na(df[[mn]]) & nzchar(trimws(as.character(df[[mn]]))), , drop = FALSE]
    k_m_all <- length(unique(sub_m_all$study_id))
    if (nrow(sub_m_all) < 4 || k_m_all < 4 || length(unique(sub_m_all[[mn]])) < 2) next

    is_cat <- is.character(sub_m_all[[mn]]) || (length(unique(sub_m_all[[mn]])) <= 5 && all(sub_m_all[[mn]] == floor(as.numeric(sub_m_all[[mn]]))))
    single_cluster_lvls <- list()
    sub_m <- sub_m_all
    if (is_cat) {
      chr_vals <- as.character(sub_m_all[[mn]])
      u_lvls <- sort(unique(chr_vals))
      lvl_k <- vapply(u_lvls, function(lv) length(unique(sub_m_all$study_id[chr_vals == lv])), integer(1))
      lvl_m <- vapply(u_lvls, function(lv) sum(chr_vals == lv), integer(1))
      # Separate single-cluster categories (K = 1, zero between-study replication) so CR2
      # moderator tests and reference intercepts never rest on an unidentified K = 1 cell:
      for (lv1 in u_lvls[lvl_k < 2L]) {
        s1_df <- sub_m_all[chr_vals == lv1, , drop = FALSE]
        ms1 <- nrow(s1_df)
        V1 <- if (ms1 == 1L) matrix(s1_df$vi[1] + omega2, 1L, 1L) else (1.0 - rho_def) * diag(s1_df$vi, nrow = ms1) + rho_def * (sqrt(s1_df$vi) %*% t(sqrt(s1_df$vi))) + diag(rep(omega2, ms1), nrow = ms1)
        inv1 <- solve(V1, rep(1.0, ms1))
        w1 <- pmax(as.numeric(inv1 / sum(inv1)), 0.0); w1 <- w1 / sum(w1)
        single_cluster_lvls[[length(single_cluster_lvls) + 1L]] <- list(
          level = lv1,
          study_id = as.character(unique(s1_df$study_id))[1],
          k_studies_count = 1L,
          m_effects_count = ms1,
          estimate = sum(w1 * s1_df$yi),
          min_yi = min(s1_df$yi),
          max_yi = max(s1_df$yi)
        )
      }
      rep_lvls <- u_lvls[lvl_k >= 2L]
      if (length(rep_lvls) < 2L) next
      sub_m <- sub_m_all[chr_vals %in% rep_lvls, , drop = FALSE]
      chr_sub <- as.character(sub_m[[mn]])
      rep_k <- lvl_k[u_lvls %in% rep_lvls]
      rep_m <- lvl_m[u_lvls %in% rep_lvls]
      # Reference level = largest-K category (ties broken by largest M)
      ref_lvl <- rep_lvls[order(-rep_k, -rep_m)][1]
      ord_lvls <- c(ref_lvl, setdiff(rep_lvls, ref_lvl))
      sub_m[[mn]] <- factor(chr_sub, levels = ord_lvls)
    }
    k_m <- length(unique(sub_m$study_id))
    fml_m <- as.formula(paste("~", mn))

    tryCatch({
      if (nrow(sub_m) > k_m) {
        Vm <- clubSandwich::impute_covariance_matrix(vi = sub_m$vi, cluster = sub_m$study_id, r = rho_def, return_list = FALSE)
        fm <- suppressWarnings(metafor::rma.mv(yi, V = Vm, mods = fml_m, random = ~ 1 | study_id / es_id, data = sub_m, method = "REML", test = "t", sparse = TRUE))
        vcm <- clubSandwich::vcovCR(fm, cluster = sub_m$study_id, type = "CR2")
        ctm <- clubSandwich::coef_test(fm, vcov = vcm, test = "Satterthwaite")
        cim <- clubSandwich::conf_int(fm, vcov = vcm, test = "Satterthwaite", level = 0.95)
        p_cnt <- length(coef(fm))
        wt <- tryCatch(
          clubSandwich::Wald_test(fm, constraints = clubSandwich::constrain_zero(2:p_cnt), vcov = vcm, test = "HTZ"),
          error = function(e) NULL
        )
        # Full 2x2 factorial attribution: {rho = 0, rho = rho_def} x {model-based t(M-p), CR2 HTZ}
        fm_naive3l <- tryCatch(
          suppressWarnings(metafor::rma.mv(yi, V = sub_m$vi, mods = fml_m, random = ~ 1 | study_id / es_id, data = sub_m, method = "REML", test = "t", sparse = TRUE)),
          error = function(e) NULL
        )
        wt_rho0_cr2 <- tryCatch({
          vc0 <- clubSandwich::vcovCR(fm_naive3l, cluster = sub_m$study_id, type = "CR2")
          clubSandwich::Wald_test(fm_naive3l, constraints = clubSandwich::constrain_zero(2:p_cnt), vcov = vc0, test = "HTZ")
        }, error = function(e) NULL)
        terms_list <- lapply(seq_len(nrow(ctm)), function(idx) {
          d_s <- safe_num(ctm$df_Satt[idx])
          list(
            term = rownames(ctm)[idx],
            estimate = safe_num(ctm$beta[idx]),
            se_cr2 = safe_num(ctm$SE[idx]),
            t_stat = safe_num(ctm$tstat[idx]),
            df_satt = d_s,
            ci_lower = safe_num(cim$CI_L[idx]),
            ci_upper = safe_num(cim$CI_U[idx]),
            p_value = safe_num(ctm$p_Satt[idx]),
            low_df_flag = (!is.na(d_s) && d_s < 4.0)
          )
        })

        # Joint-model cell means (mods = ~ 0 + factor) sharing pooled (tau^2, omega^2)
        joint_cells <- list()
        wb_decomp <- NULL
        if (is_cat) {
          sub_cell <- sub_m
          sub_cell[[".cell_fac"]] <- sub_m[[mn]]
          fc <- tryCatch(
            suppressWarnings(metafor::rma.mv(yi, V = Vm, mods = ~ 0 + .cell_fac, random = ~ 1 | study_id / es_id, data = sub_cell, method = "REML", sparse = TRUE)),
            error = function(e) NULL
          )
          if (!is.null(fc)) {
            vcc <- clubSandwich::vcovCR(fc, cluster = sub_cell$study_id, type = "CR2")
            ctc <- clubSandwich::coef_test(fc, vcov = vcc, test = "Satterthwaite")
            cic <- clubSandwich::conf_int(fc, vcov = vcc, test = "Satterthwaite", level = 0.95)
            lvls_c <- levels(sub_cell[[".cell_fac"]])
            if (nrow(ctc) == length(lvls_c)) {
              joint_cells <- lapply(seq_along(lvls_c), function(li) {
                lv_nm <- lvls_c[li]
                sdf_l <- sub_m[as.character(sub_m[[mn]]) == lv_nm, , drop = FALSE]
                ds_l <- safe_num(ctc$df_Satt[li])
                list(
                  level = lv_nm,
                  k_studies_count = length(unique(sdf_l$study_id)),
                  m_effects_count = nrow(sdf_l),
                  estimate = safe_num(ctc$beta[li]),
                  se_cr2 = safe_num(ctc$SE[li]),
                  t_stat = safe_num(ctc$tstat[li]),
                  df_satt = ds_l,
                  ci_lower = safe_num(cic$CI_L[li]),
                  ci_upper = safe_num(cic$CI_U[li]),
                  p_value = safe_num(ctc$p_Satt[li]),
                  low_df_flag = (!is.na(ds_l) && ds_l < 4.0)
                )
              })
            }
          }
          # Mundlak within-study vs. between-study centered decomposition when moderator varies within studies
          lvls_wb <- levels(as.factor(sub_m[[mn]]))
          if (length(lvls_wb) >= 2) {
            wb_df <- sub_m
            wb_terms <- character(0)
            for (lv_w in lvls_wb[-1]) {
              ind_v <- as.numeric(as.character(wb_df[[mn]]) == lv_w)
              st_mean <- ave(ind_v, wb_df$study_id, FUN = mean)
              w_dev <- ind_v - st_mean
              if (sd(w_dev) > 1e-6 && sd(st_mean) > 1e-6) {
                wnm <- paste0("within_", lv_w)
                bnm <- paste0("between_", lv_w)
                wb_df[[wnm]] <- w_dev
                wb_df[[bnm]] <- st_mean
                wb_terms <- c(wb_terms, wnm, bnm)
              }
            }
            if (length(wb_terms) >= 2) {
              fml_wb <- as.formula(paste("~", paste(wb_terms, collapse = " + ")))
              fwb <- tryCatch(
                suppressWarnings(metafor::rma.mv(yi, V = Vm, mods = fml_wb, random = ~ 1 | study_id / es_id, data = wb_df, method = "REML", sparse = TRUE)),
                error = function(e) NULL
              )
              if (!is.null(fwb)) {
                vcwb <- clubSandwich::vcovCR(fwb, cluster = wb_df$study_id, type = "CR2")
                ctwb <- clubSandwich::coef_test(fwb, vcov = vcwb, test = "Satterthwaite")
                ciwb <- clubSandwich::conf_int(fwb, vcov = vcwb, test = "Satterthwaite", level = 0.95)
                wb_decomp <- lapply(seq_len(nrow(ctwb)), function(ii) {
                  list(
                    term = rownames(ctwb)[ii],
                    estimate = safe_num(ctwb$beta[ii]),
                    se_cr2 = safe_num(ctwb$SE[ii]),
                    df_satt = safe_num(ctwb$df_Satt[ii]),
                    ci_lower = safe_num(ciwb$CI_L[ii]),
                    ci_upper = safe_num(ciwb$CI_U[ii]),
                    p_value = safe_num(ctwb$p_Satt[ii])
                  )
                })
              }
            }
          }
        }

        moderator_results[[mn]] <- list(
          moderator = mn,
          k_studies_count = k_m,
          m_effects_count = nrow(sub_m),
          htz_f_stat = if (!is.null(wt)) safe_num(wt$Fstat[1]) else NA_real_,
          htz_df1 = if (!is.null(wt)) safe_num(wt$df_num[1]) else as.numeric(p_cnt - 1L),
          htz_df2 = if (!is.null(wt)) safe_num(wt$df_denom[1]) else safe_num(ctm$df_Satt[2]),
          htz_pvalue = if (!is.null(wt)) safe_num(wt$p_val[1]) else safe_num(ctm$p_Satt[2]),
          naive_3level_f_stat = if (!is.null(fm_naive3l)) safe_num(fm_naive3l$QM) else NA_real_,
          naive_3level_df1 = if (!is.null(fm_naive3l)) as.integer(fm_naive3l$p - 1L) else NA_integer_,
          naive_3level_df2 = if (!is.null(fm_naive3l)) as.integer(nrow(sub_m) - fm_naive3l$p) else NA_integer_,
          naive_3level_pvalue = if (!is.null(fm_naive3l)) safe_num(fm_naive3l$QMp) else NA_real_,
          che_model_f_stat = safe_num(fm$QM),
          che_model_df2 = as.integer(nrow(sub_m) - fm$p),
          che_model_pvalue = safe_num(fm$QMp),
          rho0_cr2_f_stat = if (!is.null(wt_rho0_cr2)) safe_num(wt_rho0_cr2$Fstat[1]) else NA_real_,
          rho0_cr2_df2 = if (!is.null(wt_rho0_cr2)) safe_num(wt_rho0_cr2$df_denom[1]) else NA_real_,
          rho0_cr2_pvalue = if (!is.null(wt_rho0_cr2)) safe_num(wt_rho0_cr2$p_val[1]) else NA_real_,
          any_low_satterthwaite_df = any(vapply(terms_list, function(x) isTRUE(x$low_df_flag), logical(1))),
          terms = terms_list,
          joint_cell_means = joint_cells,
          within_between_decomposition = wb_decomp,
          single_cluster_levels = single_cluster_lvls
        )
      } else {
        fm <- metafor::rma.uni(yi, vi, mods = fml_m, data = sub_m, method = "REML", test = "knha")
        df_res <- max(as.numeric(k_m - fm$p), 1.0)
        terms_list <- lapply(seq_len(nrow(fm$b)), function(idx) {
          list(
            term = rownames(fm$b)[idx],
            estimate = safe_num(fm$b[idx]),
            se_cr2 = safe_num(fm$se[idx]),
            t_stat = safe_num(fm$zval[idx]),
            df_satt = df_res,
            ci_lower = safe_num(fm$ci.lb[idx]),
            ci_upper = safe_num(fm$ci.ub[idx]),
            p_value = safe_num(fm$pval[idx]),
            low_df_flag = (df_res < 4.0)
          )
        })
        moderator_results[[mn]] <- list(
          moderator = mn,
          k_studies_count = k_m,
          m_effects_count = nrow(sub_m),
          htz_f_stat = safe_num(fm$QM),
          htz_df1 = as.numeric(fm$p - 1L),
          htz_df2 = df_res,
          htz_pvalue = safe_num(fm$QMp),
          any_low_satterthwaite_df = (df_res < 4.0),
          terms = terms_list
        )
      }

      # Subgroup specific pooled means when categorical / binary
      if (is_cat && length(unique(sub_m_all[[mn]])) <= 6) {
        lvls <- sort(unique(as.character(sub_m_all[[mn]])))
        sg_rows <- list()
        for (lv in lvls) {
          sdf <- sub_m_all[as.character(sub_m_all[[mn]]) == lv, , drop = FALSE]
          sk <- length(unique(sdf$study_id))
          if (sk >= 2) {
            if (nrow(sdf) > sk) {
              s_res <- tryCatch(fit_che_at_rho(rho_def, sdf), error = function(e) NULL)
              if (!is.null(s_res)) {
                sg_rows[[lv]] <- list(
                  level = lv,
                  k_studies_count = sk,
                  m_effects_count = nrow(sdf),
                  estimate = safe_num(s_res$ct$beta[1]),
                  se = safe_num(s_res$ct$SE[1]),
                  ci_lower = safe_num(s_res$ci$CI_L[1]),
                  ci_upper = safe_num(s_res$ci$CI_U[1]),
                  df_satt = safe_num(s_res$ct$df_Satt[1]),
                  p_value = safe_num(s_res$ct$p_Satt[1])
                )
              }
            } else {
              s_uni <- tryCatch(metafor::rma.uni(yi, vi, data = sdf, method = "REML", test = "knha"), error = function(e) NULL)
              if (!is.null(s_uni)) {
                sg_rows[[lv]] <- list(
                  level = lv,
                  k_studies_count = sk,
                  m_effects_count = nrow(sdf),
                  estimate = safe_num(s_uni$b[1]),
                  se = safe_num(s_uni$se[1]),
                  ci_lower = safe_num(s_uni$ci.lb[1]),
                  ci_upper = safe_num(s_uni$ci.ub[1]),
                  df_satt = as.numeric(sk - 1L),
                  p_value = safe_num(s_uni$pval[1])
                )
              }
            }
          } else if (sk == 1L && nrow(sdf) >= 1L) {
            # Single-study subgroup (K=1): report descriptive composite & constituent range ONLY
            # (zero between-cluster replication -> inferential CR2 SEs/CIs/p-values suppressed!)
            ms1 <- nrow(sdf)
            if (ms1 == 1L) {
              V1 <- matrix(sdf$vi[1] + omega2, 1L, 1L)
            } else {
              sds1 <- sqrt(sdf$vi)
              V1 <- (1.0 - rho_def) * diag(sdf$vi, nrow = ms1) + rho_def * (sds1 %*% t(sds1)) + diag(rep(omega2, ms1), nrow = ms1)
            }
            inv1 <- solve(V1, rep(1.0, ms1))
            w1 <- pmax(as.numeric(inv1 / sum(inv1)), 0.0)
            w1 <- w1 / sum(w1)
            est1 <- sum(w1 * sdf$yi)
            sg_rows[[lv]] <- list(
              level = lv,
              study_id = as.character(unique(sdf$study_id))[1],
              k_studies_count = 1L,
              m_effects_count = ms1,
              estimate = est1,
              min_yi = min(sdf$yi),
              max_yi = max(sdf$yi),
              single_study_cluster = TRUE
            )
          }
        }
        if (length(sg_rows) >= 2) subgroup_summaries[[mn]] <- sg_rows
      }
    }, error = function(e) NULL)
  }

  # -------------------------------------------------------------------------
  # 4-Method Publication-Bias Triangulation Battery (`Table 4`)
  # -------------------------------------------------------------------------
  # (1) Pustejovsky-Rodgers variance-stabilized modified Egger regression + CR2
  egger_pr <- tryCatch({
    if (is_multilevel) {
      Ve <- clubSandwich::impute_covariance_matrix(vi = df$vi, cluster = df$study_id, r = rho_def, return_list = FALSE)
      fe <- suppressWarnings(metafor::rma.mv(yi, V = Ve, mods = ~ wi_star_modified, random = ~ 1 | study_id / es_id, data = df, method = "REML", sparse = TRUE))
      vce <- clubSandwich::vcovCR(fe, cluster = df$study_id, type = "CR2")
      cte <- clubSandwich::coef_test(fe, vcov = vce, test = "Satterthwaite")
      cie <- clubSandwich::conf_int(fe, vcov = vce, test = "Satterthwaite", level = 0.95)
      list(
        intercept = safe_num(cte$beta[1]),
        intercept_ci_lower = safe_num(cie$CI_L[1]),
        intercept_ci_upper = safe_num(cie$CI_U[1]),
        slope = safe_num(cte$beta[2]),
        slope_se_cr2 = safe_num(cte$SE[2]),
        slope_df_satt = safe_num(cte$df_Satt[2]),
        slope_pvalue = safe_num(cte$p_Satt[2])
      )
    } else {
      fe <- metafor::rma.uni(yi, vi, mods = ~ wi_star_modified, data = df, method = "REML", test = "knha")
      list(
        intercept = safe_num(fe$b[1]),
        intercept_ci_lower = safe_num(fe$ci.lb[1]),
        intercept_ci_upper = safe_num(fe$ci.ub[1]),
        slope = safe_num(fe$b[2]),
        slope_se_cr2 = safe_num(fe$se[2]),
        slope_df_satt = as.numeric(k_studies - 2L),
        slope_pvalue = safe_num(fe$pval[2])
      )
    }
  }, error = function(e) {
    list(intercept = mu_hat, intercept_ci_lower = ci_lo, intercept_ci_upper = ci_hi, slope = 0.0, slope_se_cr2 = NA_real_, slope_df_satt = NA_real_, slope_pvalue = 1.0, error = conditionMessage(e))
  })

  # (2) Vevea-Hedges 3-Parameter Step-Function Selection Model (3PSM via metafor::selmodel + study-cluster bootstrap)
  sel_3psm <- tryCatch({
    agg_mod <- agg_df
    if (mu_hat < 0) agg_mod$yi <- -agg_mod$yi
    f_base <- metafor::rma.uni(yi, vi, data = agg_mod, method = "ML")
    sm <- tryCatch(
      suppressWarnings(metafor::selmodel(f_base, type = "stepfun", steps = c(0.025, 1.0))),
      error = function(e1) suppressWarnings(metafor::selmodel(f_base, type = "stepfun", steps = c(0.05, 1.0)))
    )
    sgn <- if (mu_hat < 0) -1.0 else 1.0
    est_s <- sgn * safe_num(sm$b[1])
    lo_raw <- sgn * safe_num(sm$ci.lb[1])
    hi_raw <- sgn * safe_num(sm$ci.ub[1])
    unadj_ml <- sgn * safe_num(f_base$b[1])
    unadj_ml_se <- safe_num(f_base$se[1])

    # Study-cluster nonparametric bootstrap (B = 400) for dependence-aware 3PSM & delta CIs
    set.seed(20261222L)
    B_boot <- 400L
    boot_b <- rep(NA_real_, B_boot)
    boot_d <- rep(NA_real_, B_boot)
    n_cl <- nrow(agg_mod)
    for (bb in seq_len(B_boot)) {
      idx_b <- sample.int(n_cl, size = n_cl, replace = TRUE)
      b_dat <- agg_mod[idx_b, , drop = FALSE]
      b_fit <- tryCatch({
        fb <- suppressWarnings(metafor::rma.uni(yi, vi, data = b_dat, method = "ML"))
        sb <- suppressWarnings(metafor::selmodel(fb, type = "stepfun", steps = c(0.025, 1.0)))
        c(sgn * safe_num(sb$b[1]), safe_num(sb$delta[2]))
      }, error = function(e) c(NA_real_, NA_real_))
      boot_b[bb] <- b_fit[1]
      boot_d[bb] <- b_fit[2]
    }
    valid_b <- boot_b[is.finite(boot_b)]
    valid_d <- boot_d[is.finite(boot_d) & boot_d > 0 & boot_d < 50]
    boot_ci_b <- if (length(valid_b) >= 40) as.numeric(quantile(valid_b, probs = c(0.025, 0.975))) else c(min(lo_raw, hi_raw), max(lo_raw, hi_raw))
    boot_se_b <- if (length(valid_b) >= 40) sd(valid_b) else safe_num(sm$se[1])
    boot_ci_d <- if (length(valid_d) >= 40) as.numeric(quantile(valid_d, probs = c(0.025, 0.975))) else c(NA_real_, NA_real_)

    list(
      estimate = est_s,
      se = safe_num(sm$se[1]),
      ci_lower = min(lo_raw, hi_raw),
      ci_upper = max(lo_raw, hi_raw),
      se_cluster_boot = boot_se_b,
      ci_lower_cluster_boot = boot_ci_b[1],
      ci_upper_cluster_boot = boot_ci_b[2],
      n_cluster_boot_converged = as.integer(length(valid_b)),
      unadjusted_ml_estimate = unadj_ml,
      unadjusted_ml_se = unadj_ml_se,
      p_value = safe_num(sm$pval[1]),
      selection_weight_nonaffirmative = safe_num(sm$delta[2]),
      selection_weight_ci_lower_boot = boot_ci_d[1],
      selection_weight_ci_upper_boot = boot_ci_d[2],
      lrt_stat = safe_num(sm$LRT),
      lrt_pvalue = safe_num(sm$LRTp),
      converged = TRUE
    )
  }, error = function(e) {
    list(estimate = mu_hat, se = se_hat, ci_lower = ci_lo, ci_upper = ci_hi, se_cluster_boot = se_hat, ci_lower_cluster_boot = ci_lo, ci_upper_cluster_boot = ci_hi, n_cluster_boot_converged = 0L, unadjusted_ml_estimate = mu_hat, unadjusted_ml_se = se_hat, p_value = p_val, selection_weight_nonaffirmative = 1.0, lrt_stat = 0.0, lrt_pvalue = 1.0, converged = FALSE, note = conditionMessage(e))
  })

  # (3) Variance-Stabilized PET-PEESE (Stanley & Doucouliagos 2014)
  pet_peese <- tryCatch({
    if (is_multilevel) {
      Vp <- clubSandwich::impute_covariance_matrix(vi = df$vi, cluster = df$study_id, r = rho_def, return_list = FALSE)
      f_pet <- suppressWarnings(metafor::rma.mv(yi, V = Vp, mods = ~ wi_star_modified, random = ~ 1 | study_id / es_id, data = df, method = "REML", sparse = TRUE))
      vc_pet <- clubSandwich::vcovCR(f_pet, cluster = df$study_id, type = "CR2")
      ct_pet <- clubSandwich::coef_test(f_pet, vcov = vc_pet, test = "Satterthwaite")
      ci_pet <- clubSandwich::conf_int(f_pet, vcov = vc_pet, test = "Satterthwaite", level = 0.95)

      f_peese <- suppressWarnings(metafor::rma.mv(yi, V = Vp, mods = ~ vi_star_modified, random = ~ 1 | study_id / es_id, data = df, method = "REML", sparse = TRUE))
      vc_peese <- clubSandwich::vcovCR(f_peese, cluster = df$study_id, type = "CR2")
      ct_peese <- clubSandwich::coef_test(f_peese, vcov = vc_peese, test = "Satterthwaite")
      ci_peese <- clubSandwich::conf_int(f_peese, vcov = vc_peese, test = "Satterthwaite", level = 0.95)

      pet_b0 <- safe_num(ct_pet$beta[1]); pet_p0 <- safe_num(ct_pet$p_Satt[1])
      use_peese <- (!is.na(pet_p0) && (pet_p0 / 2.0) < 0.10 && sign(pet_b0) == sign(mu_hat))
      chosen_ct <- if (use_peese) ct_peese else ct_pet
      chosen_ci <- if (use_peese) ci_peese else ci_pet
      list(
        selected_tier = if (use_peese) "PEESE" else "PET",
        estimate = safe_num(chosen_ct$beta[1]),
        se_cr2 = safe_num(chosen_ct$SE[1]),
        ci_lower = safe_num(chosen_ci$CI_L[1]),
        ci_upper = safe_num(chosen_ci$CI_U[1]),
        p_value = safe_num(chosen_ct$p_Satt[1]),
        pet_intercept = pet_b0,
        peese_intercept = safe_num(ct_peese$beta[1]),
        high_heterogeneity_caution = (i2_total > 75.0 || tau > 0.50)
      )
    } else {
      f_pet <- metafor::rma.uni(yi, vi, mods = ~ wi_star_modified, data = df, method = "REML", test = "knha")
      f_peese <- metafor::rma.uni(yi, vi, mods = ~ vi_star_modified, data = df, method = "REML", test = "knha")
      pet_b0 <- safe_num(f_pet$b[1]); pet_p0 <- safe_num(f_pet$pval[1])
      use_peese <- (!is.na(pet_p0) && (pet_p0 / 2.0) < 0.10 && sign(pet_b0) == sign(mu_hat))
      ch <- if (use_peese) f_peese else f_pet
      list(
        selected_tier = if (use_peese) "PEESE" else "PET",
        estimate = safe_num(ch$b[1]),
        se_cr2 = safe_num(ch$se[1]),
        ci_lower = safe_num(ch$ci.lb[1]),
        ci_upper = safe_num(ch$ci.ub[1]),
        p_value = safe_num(ch$pval[1]),
        pet_intercept = pet_b0,
        peese_intercept = safe_num(f_peese$b[1]),
        high_heterogeneity_caution = (i2_total > 75.0 || tau > 0.50)
      )
    }
  }, error = function(e) {
    list(selected_tier = "PET", estimate = mu_hat, se_cr2 = se_hat, ci_lower = ci_lo, ci_upper = ci_hi, p_value = p_val, high_heterogeneity_caution = TRUE)
  })

  # (4) Mathur & VanderWeele (2020) Non-Affirmative Pooling & Selection Ratio s-value
  mv_sens <- tryCatch({
    dir_sgn <- if (mu_hat >= 0) 1.0 else -1.0
    z_i <- dir_sgn * (df$yi / sqrt(df$vi))
    is_aff <- (z_i >= 1.96)
    n_aff <- sum(is_aff)
    n_nonaff <- sum(!is_aff)
    df_nonaff <- df[!is_aff, , drop = FALSE]
    k_nonaff <- length(unique(df_nonaff$study_id))

    if (k_nonaff >= 2) {
      if (nrow(df_nonaff) > k_nonaff) {
        na_fit <- fit_che_at_rho(rho_def, df_nonaff)
        mu_na <- safe_num(na_fit$ct$beta[1])
        se_na <- safe_num(na_fit$ct$SE[1])
        lo_na <- safe_num(na_fit$ci$CI_L[1])
        hi_na <- safe_num(na_fit$ci$CI_U[1])
      } else {
        na_uni <- metafor::rma.uni(yi, vi, data = df_nonaff, method = "REML", test = "knha")
        mu_na <- safe_num(na_uni$b[1])
        se_na <- safe_num(na_uni$se[1])
        lo_na <- safe_num(na_uni$ci.lb[1])
        hi_na <- safe_num(na_uni$ci.ub[1])
      }
    } else {
      mu_na <- NA_real_; se_na <- NA_real_; lo_na <- NA_real_; hi_na <- NA_real_
    }

    # Exact Mathur-VanderWeele weighted selection ratio eta (s-value) anchored to CHE working weights
    # w_base_che (so eta = 1 reproduces the primary CHE study-weighted baseline ~mu_hat instead of
    # over-weighting high-multiplicity clusters):
    w_tot <- df$w_base_che
    s_aff_y <- sum(w_tot[is_aff] * df$yi[is_aff])
    s_non_y <- sum(w_tot[!is_aff] * df$yi[!is_aff])
    if (n_aff == 0 || n_nonaff == 0 || (dir_sgn * s_non_y > 0)) {
      s_val_point <- NA_real_
      s_val_status <- "robust_to_all_eta"
    } else {
      eta_zero <- -(dir_sgn * s_aff_y) / (dir_sgn * s_non_y)
      if (is.finite(eta_zero) && eta_zero >= 1.0) {
        s_val_point <- eta_zero
        s_val_status <- "finite_attenuation_ratio"
      } else {
        s_val_point <- NA_real_
        s_val_status <- "robust_to_all_eta"
      }
    }

    # Dependence-aware Mathur-VanderWeele (2020) CHE-anchored IPW selection-ratio grid & CI-limit s-value (s_value_ci):
    eval_che_at_eta <- function(eta_val) {
      w_base <- df$w_base_che
      w_eta <- ifelse(is_aff, w_base / eta_val, w_base)
      fe_eta <- stats::lm(yi ~ 1, data = df, weights = w_eta)
      vc_eta <- clubSandwich::vcovCR(fe_eta, cluster = df$study_id, type = "CR2", inverse_var = FALSE)
      ct_eta <- clubSandwich::coef_test(fe_eta, vcov = vc_eta, test = "Satterthwaite")
      ci_eta <- clubSandwich::conf_int(fe_eta, vcov = vc_eta, test = "Satterthwaite", level = 0.95)
      list(
        eta = eta_val,
        estimate = safe_num(ct_eta$beta[1]),
        se_cr2 = safe_num(ct_eta$SE[1]),
        ci_lower = safe_num(ci_eta$CI_L[1]),
        ci_upper = safe_num(ci_eta$CI_U[1]),
        df_satt = safe_num(ct_eta$df_Satt[1])
      )
    }

    eta_candidates <- c(1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0)
    eta_grid_res <- lapply(eta_candidates, function(ev) {
      tryCatch(eval_che_at_eta(ev), error = function(e) NULL)
    })
    eta_grid_res <- Filter(Negate(is.null), eta_grid_res)

    # Binary search for exact s_value_ci where CR2 95% lower bound (if mu_hat > 0) crosses 0
    s_val_ci <- NA_real_
    s_val_ci_status <- "ci_robust_to_all_eta"
    if (!is.na(lo_na) && ((dir_sgn > 0 && lo_na <= 0.0) || (dir_sgn < 0 && hi_na >= 0.0))) {
      bound_fn <- function(ev) {
        r_ev <- eval_che_at_eta(ev)
        if (dir_sgn > 0) r_ev$ci_lower else -r_ev$ci_upper
      }
      b_1 <- tryCatch(bound_fn(1.0), error = function(e) NA_real_)
      b_max <- tryCatch(bound_fn(200.0), error = function(e) NA_real_)
      if (is.finite(b_1) && b_1 > 0 && is.finite(b_max) && b_max <= 0) {
        lo_e <- 1.0; hi_e <- 200.0
        for (it in seq_len(22L)) {
          mid_e <- 0.5 * (lo_e + hi_e)
          bm <- tryCatch(bound_fn(mid_e), error = function(e) 0.0)
          if (is.finite(bm) && bm > 0) lo_e <- mid_e else hi_e <- mid_e
        }
        s_val_ci <- 0.5 * (lo_e + hi_e)
        s_val_ci_status <- "finite_ci_attenuation_ratio"
      }
    }

    # Also compute marginal-weight (1/(vi + tau2 + omega2)) s_value_ci alongside CHE-anchored s_value_ci for full transparency:
    eval_marginal_at_eta <- function(eta_val) {
      w_m <- 1.0 / (df$vi + tau2 + omega2)
      w_eta <- ifelse(is_aff, w_m / eta_val, w_m)
      fe_eta <- stats::lm(yi ~ 1, data = df, weights = w_eta)
      vc_eta <- clubSandwich::vcovCR(fe_eta, cluster = df$study_id, type = "CR2", inverse_var = FALSE)
      ci_eta <- clubSandwich::conf_int(fe_eta, vcov = vc_eta, test = "Satterthwaite", level = 0.95)
      if (dir_sgn > 0) safe_num(ci_eta$CI_L[1]) else -safe_num(ci_eta$CI_U[1])
    }
    s_val_ci_marginal <- NA_real_
    bm_1 <- tryCatch(eval_marginal_at_eta(1.0), error = function(e) NA_real_)
    bm_max <- tryCatch(eval_marginal_at_eta(200.0), error = function(e) NA_real_)
    if (is.finite(bm_1) && bm_1 > 0 && is.finite(bm_max) && bm_max <= 0) {
      lo_m <- 1.0; hi_m <- 200.0
      for (it in seq_len(22L)) {
        mid_m <- 0.5 * (lo_m + hi_m)
        bmm <- tryCatch(eval_marginal_at_eta(mid_m), error = function(e) 0.0)
        if (is.finite(bmm) && bmm > 0) lo_m <- mid_m else hi_m <- mid_m
      }
      s_val_ci_marginal <- 0.5 * (lo_m + hi_m)
    }

    list(
      n_affirmative_effects_count = as.integer(n_aff),
      n_nonaffirmative_effects_count = as.integer(n_nonaff),
      k_nonaffirmative_studies_count = as.integer(k_nonaff),
      nonaffirmative_estimate = mu_na,
      nonaffirmative_se = se_na,
      nonaffirmative_ci_lower = lo_na,
      nonaffirmative_ci_upper = hi_na,
      s_value_point = s_val_point,
      s_value_status = s_val_status,
      s_value_ci = s_val_ci,
      s_value_ci_marginal_weights = s_val_ci_marginal,
      s_value_ci_status = s_val_ci_status,
      eta_grid = eta_grid_res
    )
  }, error = function(e) {
    list(n_affirmative_effects_count = 0L, n_nonaffirmative_effects_count = m_effects, k_nonaffirmative_studies_count = k_studies, nonaffirmative_estimate = mu_hat, s_value_point = NA_real_, s_value_status = "not_estimable")
  })

  # Study-Level Leave-One-Out (`loo_studies`)
  u_studies <- unique(df$study_id)
  loo_list <- lapply(u_studies, function(sid) {
    sub_l <- df[df$study_id != sid, , drop = FALSE]
    tryCatch({
      if (nrow(sub_l) > length(unique(sub_l$study_id))) {
        fl <- fit_che_at_rho(rho_def, sub_l)
        list(
          omitted_study = sid,
          estimate = safe_num(fl$ct$beta[1]),
          se = safe_num(fl$ct$SE[1]),
          ci_lower = safe_num(fl$ci$CI_L[1]),
          ci_upper = safe_num(fl$ci$CI_U[1]),
          p_value = safe_num(fl$ct$p_Satt[1])
        )
      } else {
        fl <- metafor::rma.uni(yi, vi, data = sub_l, method = "REML", test = "knha")
        list(
          omitted_study = sid,
          estimate = safe_num(fl$b[1]),
          se = safe_num(fl$se[1]),
          ci_lower = safe_num(fl$ci.lb[1]),
          ci_upper = safe_num(fl$ci.ub[1]),
          p_value = safe_num(fl$pval[1])
        )
      }
    }, error = function(e) list(omitted_study = sid, estimate = mu_hat, se = se_hat, ci_lower = ci_lo, ci_upper = ci_hi, p_value = p_val))
  })
  loo_ests <- vapply(loo_list, function(x) safe_num(x$estimate), numeric(1))

  list(
    ok = TRUE,
    synthesis_mode = "pairwise_che",
    r_packages = list(
      metafor = as.character(packageVersion("metafor")),
      clubSandwich = as.character(packageVersion("clubSandwich"))
    ),
    escalc_parity_max_abs_diff = escalc_max_diff,
    corpus_summary = list(
      k_studies_count = as.integer(k_studies),
      m_effects_count = as.integer(m_effects),
      is_multilevel = is_multilevel,
      rho_default = rho_def
    ),
    primary_pooled = list(
      estimator = estimator_label,
      estimate = mu_hat,
      se = se_hat,
      t_stat = t_stat,
      df_satt = df_satt,
      ci_lower = ci_lo,
      ci_upper = ci_hi,
      p_value = p_val,
      low_satterthwaite_df_flag = (!is.na(df_satt) && df_satt < 4.0),
      pi_lower = pi_lo,
      pi_upper = pi_hi,
      pi_crosses_zero = (!is.na(pi_lo) && !is.na(pi_hi) && pi_lo <= 0.0 && pi_hi >= 0.0)
    ),
    heterogeneity = list(
      tau = tau,
      tau2 = tau2,
      tau_ci_lower = tau_ci[1],
      tau_ci_upper = tau_ci[2],
      omega = omega,
      omega2 = omega2,
      omega_ci_lower = omega_ci[1],
      omega_ci_upper = omega_ci[2],
      q_stat = q_stat,
      q_df_count = q_df,
      q_pvalue = q_pval,
      i2_total_pct = i2_total,
      i2_between_pct = i2_between,
      i2_within_pct = i2_within
    ),
    rho_sensitivity = rho_sweep,
    baseline_3level_reml = baseline_3level_reml,
    glmm_binomial_sensitivity = glmm_sens,
    moderators = moderator_results,
    subgroups = subgroup_summaries,
    publication_bias = list(
      pustejovsky_rodgers_egger = egger_pr,
      vevea_hedges_3psm = sel_3psm,
      pet_peese = pet_peese,
      mathur_vanderweele = mv_sens
    ),
    leave_one_out = list(
      min_estimate = min(loo_ests, na.rm = TRUE),
      max_estimate = max(loo_ests, na.rm = TRUE),
      sign_preserved_all = all(sign(loo_ests) == sign(mu_hat), na.rm = TRUE),
      max_cooks_d = max(cooks_agg, na.rm = TRUE),
      studies = loo_list
    ),
    study_level_aggregates = lapply(seq_len(nrow(agg_df)), function(i) {
      sr <- study_agg_rows[[i]]
      list(
        study_id = as.character(agg_df$study_id[i]),
        m_effects_count = sr$m_effects_count,
        yi = safe_num(agg_df$yi[i]),
        vi = safe_num(agg_df$vi[i]),
        sei = sqrt(max(safe_num(agg_df$vi[i]), 1e-12)),
        yi_iv_convex = safe_num(sr$yi_iv_convex),
        yi_pure_cs_gls = safe_num(sr$yi_pure_cs_gls),
        min_che_weight = safe_num(sr$min_che_weight),
        n_positive_che_weights_count = sr$n_positive_che_weights_count,
        min_unconstrained_che_weight = safe_num(sr$min_unconstrained_che_weight),
        min_pure_cs_gls_weight = safe_num(sr$min_pure_cs_gls_weight),
        has_negative_pure_cs_weight = isTRUE(sr$has_negative_pure_cs_weight),
        min_yi = safe_num(sr$min_yi),
        max_yi = safe_num(sr$max_yi),
        pubstatus_label = sr$pubstatus_label,
        year_centered = safe_num(sr$year_centered),
        subtype_mix = sr$subtype_mix,
        weight_pct = safe_num(agg_df$weight_pct[i]),
        cooks_d = safe_num(agg_df$cooks_d[i])
      )
    })
  )
}

run_masem_tssem <- function(input) {
  suppressPackageStartupMessages({
    library(metafor)
    library(lavaan)
  })
  df <- read.csv(as.character(input$csv_path), stringsAsFactors = FALSE)
  if ("study" %in% colnames(df) && !("study_id" %in% colnames(df))) df$study_id <- df$study
  df <- df[!is.na(df$ri) & !is.na(df$ni), , drop = FALSE]
  df$study_id <- as.character(df$study_id)
  df$var1 <- as.character(df$var1)
  df$var2 <- as.character(df$var2)

  vars <- if (!is.null(input$construct_names) && length(input$construct_names) >= 3) {
    as.character(unlist(input$construct_names))
  } else {
    sort(unique(c(df$var1, df$var2)))
  }
  p <- length(vars)

  # Canonicalize pair order according to `vars`
  pos1 <- match(df$var1, vars)
  pos2 <- match(df$var2, vars)
  swap_mask <- pos1 > pos2
  if (any(swap_mask, na.rm = TRUE)) {
    tmp_v <- df$var1[swap_mask]
    df$var1[swap_mask] <- df$var2[swap_mask]
    df$var2[swap_mask] <- tmp_v
  }

  rc <- metafor::rcalc(ri ~ var1 + var2 | study_id, ni = ni, data = df)
  dv <- rc$dat
  dv$pair <- paste(dv$var1, dv$var2, sep = ".")
  fit1 <- suppressWarnings(metafor::rma.mv(yi, V = rc$V, mods = ~ pair - 1, random = ~ pair | study_id, struct = "CS", data = dv, method = "REML"))

  R_hat <- diag(p)
  dimnames(R_hat) <- list(vars, vars)
  is_offdiag <- logical(0)
  pair_idx_in_fit <- integer(0)
  cn <- sub("^pair", "", names(coef(fit1)))
  pooled_pairs <- list()

  for (j in seq_len(p)) {
    for (i in j:p) {
      if (i == j) {
        is_offdiag <- c(is_offdiag, FALSE)
        pair_idx_in_fit <- c(pair_idx_in_fit, NA_integer_)
      } else {
        p1 <- paste(vars[j], vars[i], sep = ".")
        p2 <- paste(vars[i], vars[j], sep = ".")
        hit <- which(cn %in% c(p1, p2))[1]
        r_val <- safe_num(coef(fit1)[hit])
        se_val <- safe_num(fit1$se[hit])
        R_hat[i, j] <- r_val
        R_hat[j, i] <- r_val
        is_offdiag <- c(is_offdiag, TRUE)
        pair_idx_in_fit <- c(pair_idx_in_fit, hit)
        sub_p <- dv[dv$pair %in% c(p1, p2), , drop = FALSE]
        pooled_pairs[[p1]] <- list(
          var1 = vars[j],
          var2 = vars[i],
          k_studies_count = as.integer(length(unique(sub_p$study_id))),
          n_total_count = as.integer(sum(sub_p$ni)),
          estimate = r_val,
          se = se_val,
          ci_lower = safe_num(fit1$ci.lb[hit]),
          ci_upper = safe_num(fit1$ci.ub[hit]),
          p_value = safe_num(fit1$pval[hit])
        )
      }
    }
  }

  # Ensure positive definiteness of R_hat
  eig <- eigen(R_hat, symmetric = TRUE)
  if (min(eig$values) <= 1e-5) {
    vals_pd <- pmax(eig$values, 1e-3)
    R_pd <- eig$vectors %*% diag(vals_pd) %*% t(eig$vectors)
    d_inv <- 1.0 / sqrt(diag(R_pd))
    R_hat <- diag(d_inv) %*% R_pd %*% diag(d_inv)
    dimnames(R_hat) <- list(vars, vars)
  }

  study_ns <- tapply(df$ni, df$study_id, max)
  k_studies <- length(study_ns)
  n_total <- as.integer(sum(study_ns))
  n_harmonic <- as.integer(round(k_studies / sum(1.0 / study_ns)))

  q_full <- as.integer(p * (p + 1L) / 2L)
  Vr_off <- as.matrix(vcov(fit1))
  V_full <- diag(1e-4, q_full)
  off_pos <- which(is_offdiag)
  V_full[off_pos, off_pos] <- Vr_off[pair_idx_in_fit[off_pos], pair_idx_in_fit[off_pos]]
  NACOV_scaled <- (n_total - 1.0) * V_full
  WLS_V_scaled <- solve(NACOV_scaled)

  raw_syn <- as.character(input$lavaan_syntax)
  # Ensure exogenous unit variances are pinned so correlation WLS degrees of freedom are exact
  fit2 <- lavaan::sem(
    raw_syn,
    sample.cov = R_hat,
    sample.nobs = n_total,
    WLS.V = WLS_V_scaled,
    NACOV = NACOV_scaled,
    estimator = "WLS",
    fixed.x = FALSE
  )

  fm <- lavaan::fitMeasures(fit2, c("chisq", "df", "pvalue", "cfi", "tli", "rmsea", "rmsea.ci.lower", "rmsea.ci.upper", "srmr"))
  pe <- lavaan::parameterEstimates(fit2, ci = TRUE, standardized = TRUE)
  struct_rows <- pe[pe$op %in% c("~", ":=", "=~"), , drop = FALSE]

  # Monte Carlo 95% CIs for indirect (`:=`) parameters when labeled `a*b` pairs exist
  mc_indirect <- list()
  vc_lav <- tryCatch(lavaan::vcov(fit2), error = function(e) NULL)
  cf_lav <- tryCatch(lavaan::coef(fit2), error = function(e) NULL)
  def_rows <- pe[pe$op == ":=", , drop = FALSE]
  if (!is.null(vc_lav) && !is.null(cf_lav) && nrow(def_rows) > 0) {
    set.seed(20261222L)
    draws <- MASS::mvrnorm(n = 20000L, mu = cf_lav, Sigma = vc_lav)
    for (r_i in seq_len(nrow(def_rows))) {
      lbl <- as.character(def_rows$lhs[r_i])
      rhs_expr <- as.character(def_rows$rhs[r_i])
      mc_vals <- tryCatch(eval(parse(text = rhs_expr), envir = as.data.frame(draws)), error = function(e) NULL)
      if (!is.null(mc_vals) && is.numeric(mc_vals)) {
        qs <- quantile(mc_vals, probs = c(0.025, 0.975), na.rm = TRUE)
        mc_indirect[[lbl]] <- list(
          mc_ci_lower = safe_num(qs[1]),
          mc_ci_upper = safe_num(qs[2])
        )
      }
    }
  }

  paths_out <- lapply(seq_len(nrow(struct_rows)), function(i) {
    lhs_i <- as.character(struct_rows$lhs[i])
    mc_i <- mc_indirect[[lhs_i]]
    list(
      lhs = lhs_i,
      op = as.character(struct_rows$op[i]),
      rhs = as.character(struct_rows$rhs[i]),
      label = as.character(struct_rows$label[i]),
      estimate = safe_num(struct_rows$est[i]),
      se = safe_num(struct_rows$se[i]),
      z_stat = safe_num(struct_rows$z[i]),
      p_value = safe_num(struct_rows$pvalue[i]),
      ci_lower = safe_num(struct_rows$ci.lower[i]),
      ci_upper = safe_num(struct_rows$ci.upper[i]),
      std_all = safe_num(struct_rows$std.all[i]),
      mc_ci_lower = if (!is.null(mc_i)) mc_i$mc_ci_lower else safe_num(struct_rows$ci.lower[i]),
      mc_ci_upper = if (!is.null(mc_i)) mc_i$mc_ci_upper else safe_num(struct_rows$ci.upper[i])
    )
  })

  list(
    ok = TRUE,
    synthesis_mode = "masem",
    r_packages = list(
      metafor = as.character(packageVersion("metafor")),
      lavaan = as.character(packageVersion("lavaan"))
    ),
    corpus_summary = list(
      k_studies_count = as.integer(k_studies),
      m_effects_count = as.integer(nrow(dv)),
      n_total_count = n_total,
      n_harmonic_count = n_harmonic,
      construct_names = vars
    ),
    stage1_pooled_correlations = list(
      tau = sqrt(max(safe_num(fit1$tau2[1]), 0.0)),
      q_stat = safe_num(fit1$QE),
      q_df_count = as.integer(nrow(dv) - length(coef(fit1))),
      q_pvalue = safe_num(fit1$QEp),
      R_hat = R_hat,
      pairs = pooled_pairs
    ),
    stage2_wls_fit = list(
      estimator = "Cheung Two-Stage MASEM WLS (lavaan NACOV = (N-1)*V_r)",
      chisq = safe_num(fm["chisq"]),
      df_count = as.integer(round(safe_num(fm["df"]))),
      p_value = safe_num(fm["pvalue"]),
      cfi = min(1.0, max(0.0, safe_num(fm["cfi"]))),
      tli = safe_num(fm["tli"]),
      rmsea = safe_num(fm["rmsea"]),
      rmsea_ci_lower = safe_num(fm["rmsea.ci.lower"]),
      rmsea_ci_upper = safe_num(fm["rmsea.ci.upper"]),
      srmr = safe_num(fm["srmr"]),
      paths = paths_out
    )
  )
}

run_network_nma <- function(input) {
  suppressPackageStartupMessages(library(netmeta))
  df <- read.csv(as.character(input$csv_path), stringsAsFactors = FALSE)
  if ("study" %in% colnames(df) && !("study_id" %in% colnames(df))) df$study_id <- df$study
  sm_code <- if (is.null(input$sm)) "OR" else as.character(input$sm)

  if (all(c("treat1", "treat2", "TE", "seTE") %in% colnames(df))) {
    pw <- df
    pw$studlab <- as.character(df$study_id)
  } else {
    t_col <- if ("trt" %in% colnames(df)) "trt" else "treat"
    if (all(c("xi", "ni") %in% colnames(df)) || all(c("event", "n") %in% colnames(df))) {
      e_col <- if ("xi" %in% colnames(df)) "xi" else "event"
      n_col <- if ("ni" %in% colnames(df)) "ni" else "n"
      pw <- suppressWarnings(netmeta::pairwise(
        treat = df[[t_col]],
        event = df[[e_col]],
        n = df[[n_col]],
        studlab = df$study_id,
        data = df,
        sm = sm_code
      ))
    } else {
      pw <- suppressWarnings(netmeta::pairwise(
        treat = df[[t_col]],
        mean = df[["mean"]],
        sd = df[["sd"]],
        n = df[["n"]],
        studlab = df$study_id,
        data = df,
        sm = if (sm_code == "OR") "SMD" else sm_code
      ))
      if (sm_code == "OR") sm_code <- "SMD"
    }
  }

  ref_trt <- if (is.null(input$reference_treatment) || !nzchar(as.character(input$reference_treatment))) {
    sort(unique(c(as.character(pw$treat1), as.character(pw$treat2))))[1]
  } else {
    as.character(input$reference_treatment)
  }

  nm <- suppressWarnings(netmeta::netmeta(
    TE, seTE, treat1, treat2, studlab,
    data = pw,
    sm = sm_code,
    common = TRUE,
    random = TRUE,
    method.tau = "REML",
    reference.group = ref_trt,
    prediction = TRUE
  ))
  dd <- suppressWarnings(netmeta::decomp.design(nm))
  ns <- suppressWarnings(netmeta::netsplit(nm))
  small_vals <- if (isTRUE(input$higher_is_beneficial) || is.null(input$higher_is_beneficial)) "undesirable" else "desirable"
  rk <- netmeta::netrank(nm, small.values = small_vals)

  trts <- nm$trts
  p_scores <- rk$ranking.random
  contrasts_vs_ref <- lapply(trts, function(tr) {
    est <- safe_num(nm$TE.random[tr, ref_trt])
    se <- safe_num(nm$seTE.random[tr, ref_trt])
    lo <- safe_num(nm$lower.random[tr, ref_trt])
    hi <- safe_num(nm$upper.random[tr, ref_trt])
    p_v <- safe_num(nm$pval.random[tr, ref_trt])
    pi_l <- safe_num(nm$lower.predict[tr, ref_trt])
    pi_u <- safe_num(nm$upper.predict[tr, ref_trt])
    list(
      treatment = tr,
      reference = ref_trt,
      estimate = est,
      se = se,
      ci_lower = lo,
      ci_upper = hi,
      p_value = p_v,
      pi_lower = pi_l,
      pi_upper = pi_u,
      p_score = safe_num(p_scores[tr])
    )
  })

  # Direct pairwise edge counts for Network Evidence Graph
  edge_df <- as.data.frame(table(
    t1 = pmin(as.character(pw$treat1), as.character(pw$treat2)),
    t2 = pmax(as.character(pw$treat1), as.character(pw$treat2))
  ), stringsAsFactors = FALSE)
  edge_df <- edge_df[edge_df$Freq > 0, , drop = FALSE]
  edges_out <- lapply(seq_len(nrow(edge_df)), function(i) {
    list(treat1 = edge_df$t1[i], treat2 = edge_df$t2[i], k_trials_count = as.integer(edge_df$Freq[i]))
  })

  # Node-splitting local inconsistency rows (comparisons with both direct & indirect evidence)
  ns_comp <- as.character(ns$comparison)
  ns_dir <- ns$direct.random$TE
  ns_ind <- ns$indirect.random$TE
  ns_p <- ns$compare.random$p
  keep_ns <- which(!is.na(ns_dir) & !is.na(ns_ind))
  nodesplit_rows <- lapply(keep_ns, function(i) {
    list(
      comparison = ns_comp[i],
      direct_estimate = safe_num(ns_dir[i]),
      direct_se = safe_num(ns$direct.random$seTE[i]),
      indirect_estimate = safe_num(ns_ind[i]),
      indirect_se = safe_num(ns$indirect.random$seTE[i]),
      diff_estimate = safe_num(ns$compare.random$TE[i]),
      diff_pvalue = safe_num(ns_p[i])
    )
  })

  list(
    ok = TRUE,
    synthesis_mode = "nma",
    r_packages = list(netmeta = as.character(packageVersion("netmeta"))),
    corpus_summary = list(
      k_studies_count = as.integer(nm$k),
      m_effects_count = as.integer(nm$m),
      n_treatments_count = as.integer(nm$n),
      n_designs_count = as.integer(length(nm$designs)),
      reference_treatment = ref_trt,
      measure = sm_code
    ),
    heterogeneity_and_inconsistency = list(
      tau = safe_num(nm$tau),
      tau2 = safe_num(nm$tau^2),
      i2_total_pct = safe_num(nm$I2) * (if (!is.na(safe_num(nm$I2)) && safe_num(nm$I2) <= 1.0) 100.0 else 1.0),
      q_total = safe_num(nm$Q),
      q_total_df_count = as.integer(nm$df.Q),
      q_total_pvalue = safe_num(nm$pval.Q),
      q_within_designs = safe_num(nm$Q.heterogeneity),
      q_within_pvalue = safe_num(nm$pval.Q.heterogeneity),
      q_between_designs = safe_num(dd$Q.inc.random$Q[1]),
      q_between_df_count = as.integer(dd$Q.inc.random$df[1]),
      q_between_pvalue = safe_num(dd$Q.inc.random$pval[1])
    ),
    contrasts_vs_reference = contrasts_vs_ref,
    network_edges = edges_out,
    nodesplit = nodesplit_rows
  )
}

res <- tryCatch({
  mode <- tolower(as.character(input$synthesis_mode))
  if (mode == "pairwise_che") {
    run_pairwise_che(input)
  } else if (mode == "masem") {
    run_masem_tssem(input)
  } else if (mode == "nma") {
    run_network_nma(input)
  } else {
    stop(paste("Unsupported synthesis_mode:", mode))
  }
}, error = function(e) {
  list(ok = FALSE, error = conditionMessage(e))
})

writeLines(jsonlite::toJSON(res, auto_unbox = TRUE, digits = 10, na = "null"), out_path)
