# Certified helper: single-group CFA via lavaan (P3).
# Input JSON: {items: {colname: [values...]}, model: "lavaan model string",
#              estimator: "MLR"|"ML" (default MLR), std_lv: true}
# Missing values: nulls in JSON -> NA -> FIML (missing = "fiml"; requires
# ML-family estimator). Items are never imputed.
# Output JSON: {fit: {cfi,tli,rmsea,srmr,chisq,df,pvalue,n}, loadings:
#              [{factor,item,est_std,se}], factor_cor: [{f1,f2,est_std}],
#              residual_cor: [{i1,i2,est_std}], converged, warnings}
#
# factor_cor carries the STANDARDIZED latent covariances, diagonal
# included. psy_omega() needs them: omega-total over a multi-factor model
# is (1'L Phi L'1) / (1'L Phi L'1 + sum theta), and without Phi the only
# computable quantity is a per-factor omega. The version of this file
# that omitted Phi is why one delivered paper reported omega-total 0.922
# for a two-factor scale whose admissible range was [0.885, 0.904]:
# 0.922 is what the UNIDIMENSIONAL formula returns, i.e. Phi taken to be
# all ones. residual_cor exists so psy_omega can refuse, rather than
# under-report, when the model declares correlated residuals.

args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
out_path <- args[[2]]

res <- tryCatch({
  suppressMessages(library(lavaan))
  dat <- as.data.frame(lapply(input$items, function(v) as.numeric(v)))
  est <- if (is.null(input$estimator)) "MLR" else input$estimator

  # Phase 1b §5: lavaan CAN do weights and clusters. A Phase 1 manuscript
  # claimed the certified wrapper "does not accept a cluster argument", which
  # was true of the wrapper and false of the software -- it told the reader the
  # design could not be handled when it could.
  weights <- if (is.null(input$weights)) NULL else as.numeric(input$weights)
  cluster <- if (is.null(input$cluster)) NULL else as.character(input$cluster)
  # Phase 1e: the variable must not be named 'ordered'. A variable of that name
  # shadows the base ordered() constructor inside lapply(); for a multi-item
  # list R happens to resolve the base function by an accident of lapply's
  # internal argument matching, but a ONE-item ordered list resolves the name to
  # a function name and errors ("object ... of mode 'function' was not found").
  # Renamed ordered_items and call as.ordered() explicitly, so the approved
  # WLSMV-primary path does not depend on that accident.
  ordered_items <- if (is.null(input$ordered)) character(0) else unlist(input$ordered)
  cluster_arg <- NULL
  if (!is.null(cluster) && length(cluster) == nrow(dat)) {
    # lavaan takes a cluster ID as a column in the data; a bare character
    # vector is read as variable names.
    dat$.cluster_id <- cluster
    cluster_arg <- ".cluster_id"
  }
  if (length(ordered_items)) {
    # Ordinal indicators are analysed as ordinal (WLSMV), not as continuous.
    dat[ordered_items] <- lapply(dat[ordered_items], as.ordered)
    est <- "WLSMV"
  }

  fit <- lavaan::cfa(
    model = input$model,
    data = dat,
    estimator = est,
    missing = if (length(ordered_items)) "pairwise" else "fiml",
    std.lv = if (is.null(input$std_lv)) TRUE else isTRUE(input$std_lv),
    sampling.weights = weights,
    cluster = cluster_arg,
    ordered = if (length(ordered_items)) ordered_items else NULL
  )
  fm <- lavaan::fitMeasures(
    fit, c("cfi", "tli", "rmsea", "srmr", "chisq", "df", "pvalue")
  )
  # robust variants when MLR
  fm_r <- tryCatch(
    lavaan::fitMeasures(fit, c("cfi.robust", "tli.robust", "rmsea.robust")),
    error = function(e) NULL
  )
  std <- lavaan::standardizedSolution(fit)
  lo <- std[std$op == "=~", c("lhs", "rhs", "est.std", "se")]
  names(lo) <- c("factor", "item", "est_std", "se")

  # Standardized latent covariances (Phi) and residual covariances
  # (off-diagonal Theta). `~~` rows cover both; split them by whether the
  # name is a declared factor.
  factors <- unique(as.character(lo$factor))
  cov_rows <- std[std$op == "~~", c("lhs", "rhs", "est.std")]
  is_lat <- cov_rows$lhs %in% factors & cov_rows$rhs %in% factors
  fc <- cov_rows[is_lat, ]
  names(fc) <- c("f1", "f2", "est_std")
  rc <- cov_rows[!is_lat & cov_rows$lhs != cov_rows$rhs, ]
  names(rc) <- c("i1", "i2", "est_std")

  # Batch 64 (B64-1e / S6): record the maximum off-diagonal pairwise correlation
  # residual separately from residual_cor (which psy_omega reads for declared
  # correlated error parameters). Guarded against 1-item / non-finite matrices.
  emp_res_max <- tryCatch({
    rv <- lavaan::lavResiduals(fit, type = "cor")
    mat <- if (is.list(rv) && !is.null(rv$cov)) rv$cov else NULL
    if (is.null(mat)) {
      mat <- tryCatch(lavaan::resid(fit, type = "cor")$cov, error = function(e) NULL)
    }
    if (is.matrix(mat) && nrow(mat) > 1L && ncol(mat) == nrow(mat)) {
      off <- abs(mat[row(mat) != col(mat)])
      off <- off[is.finite(off)]
      if (length(off) > 0L) as.numeric(max(off)) else NULL
    } else {
      NULL
    }
  }, error = function(e) NULL)

  list(
    # Phase 1e: the locked psychometric spec requires the estimator in the
    # result (primary_analysis.estimator_requirement path
    # measurement_results.P3_cfa.estimator == "WLSMV"). The helper used to
    # omit it, so generated code fell back to a hard-coded "MLR" label even
    # when the fit was WLSMV.
    estimator = est,
    fit = as.list(fm),
    fit_robust = if (is.null(fm_r)) NULL else as.list(fm_r),
    loadings = lo,
    factor_cor = fc,
    residual_cor = rc,
    empirical_residual_corr_max_abs = emp_res_max,
    n = lavaan::lavInspect(fit, "nobs"),
    converged = lavaan::lavInspect(fit, "converged"),
    warnings = character(0)
  )
}, error = function(e) list(error = conditionMessage(e)))

jsonlite::write_json(res, out_path, auto_unbox = TRUE, digits = 8, null = "null")
