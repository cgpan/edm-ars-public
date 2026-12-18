# Certified helper: single-process batch CRAN Monte Carlo & empirical reference estimators (V11 M1).
# Eliminates per-replication Rscript startup overhead (~50x speedup) by loading CRAN packages once
# and evaluating an entire batch of stacked replications (`rep_id`) inside one R process.
#
# Supported `estimator` values:
#   - "ols_cr2"            : lm() + clubSandwich::vcovCR(type = "CR2") + Satterthwaite df
#   - "lme4_reml"          : lme4::lmer(..., REML = TRUE) model-based REML SEs
#   - "lme4_cr2"           : lme4::lmer(..., REML = TRUE) + clubSandwich::vcovCR(type = "CR2") + Satterthwaite df
#   - "survey_glm"         : survey::svydesign() + survey::svyglm() Taylor linearization
#   - "lavaan_sam_croon"   : lavaan::sam(..., sam.method = "local") Croon/Local-SAM latent regression
#   - "mice_barnard_rubin" : mice::mice() + mice::pool() Barnard-Rubin multiple imputation
#
# Input JSON:
#   {
#     "csv_path": "/path/to/stacked_replications.csv",
#     "estimator": "lme4_cr2",
#     "focal_param": "treat",
#     "outcome_col": "y",
#     "predictor_cols": ["treat", "x1"],
#     "cluster_col": "cluster_id",
#     "strata_col": null,
#     "weight_col": null,
#     "x_items": ["x1", "x2", "x3"],
#     "y_items": ["y1", "y2", "y3"],
#     "m_imputations": 5,
#     "n_cores": 1
#   }

args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
out_path <- args[[2]]

res <- tryCatch({
  est_kind <- as.character(input$estimator)
  csv_path <- as.character(input$csv_path)
  if (!file.exists(csv_path)) {
    stop(paste("Stacked CSV not found:", csv_path))
  }
  df_all <- read.csv(csv_path, stringsAsFactors = FALSE)
  if (!("rep_id" %in% colnames(df_all))) {
    df_all$rep_id <- 1L
  }
  focal <- if (is.null(input$focal_param)) "" else as.character(input$focal_param)
  y_col <- if (is.null(input$outcome_col)) "y" else as.character(input$outcome_col)
  preds <- if (is.null(input$predictor_cols)) character(0) else as.character(unlist(input$predictor_cols))
  cl_col <- if (is.null(input$cluster_col) || !nzchar(as.character(input$cluster_col))) NULL else as.character(input$cluster_col)
  st_col <- if (is.null(input$strata_col) || !nzchar(as.character(input$strata_col))) NULL else as.character(input$strata_col)
  wt_col <- if (is.null(input$weight_col) || !nzchar(as.character(input$weight_col))) NULL else as.character(input$weight_col)
  n_cores <- if (is.null(input$n_cores)) 1L else max(1L, as.integer(input$n_cores))

  pkg_ver <- ""
  if (est_kind %in% c("ols_cr2", "lme4_cr2")) {
    suppressPackageStartupMessages(library(clubSandwich))
    pkg_ver <- paste0("clubSandwich=", as.character(packageVersion("clubSandwich")))
  }
  if (est_kind %in% c("lme4_reml", "lme4_cr2")) {
    suppressPackageStartupMessages(library(lme4))
    pkg_ver <- if (nzchar(pkg_ver)) paste0("lme4=", as.character(packageVersion("lme4")), ";", pkg_ver) else paste0("lme4=", as.character(packageVersion("lme4")))
  }
  if (est_kind == "survey_glm") {
    suppressPackageStartupMessages(library(survey))
    options(survey.lonely.psu = "adjust")
    pkg_ver <- paste0("survey=", as.character(packageVersion("survey")))
  }
  if (est_kind == "lavaan_sam_croon") {
    suppressPackageStartupMessages(library(lavaan))
    pkg_ver <- paste0("lavaan=", as.character(packageVersion("lavaan")))
  }
  if (est_kind == "mice_barnard_rubin") {
    suppressPackageStartupMessages(library(mice))
    pkg_ver <- paste0("mice=", as.character(packageVersion("mice")))
  }

  rhs <- if (length(preds) > 0) paste(preds, collapse = " + ") else "1"
  if (!nzchar(focal) && length(preds) > 0) {
    focal <- preds[[1]]
  }

  rep_splits <- split(df_all, df_all$rep_id)

  eval_one <- function(sub_df) {
    rid <- as.integer(sub_df$rep_id[[1]])
    tryCatch({
      if (est_kind == "ols_cr2") {
        fml <- as.formula(paste(y_col, "~", rhs))
        fit <- lm(fml, data = sub_df)
        vc <- clubSandwich::vcovCR(fit, cluster = sub_df[[cl_col]], type = "CR2")
        ct <- clubSandwich::coef_test(fit, vcov = vc, test = "Satterthwaite")
        idx <- which(rownames(ct) == focal)
        if (length(idx) == 0) idx <- 2L
        b <- as.numeric(ct$beta[idx])
        s <- as.numeric(ct$SE[idx])
        d <- max(as.numeric(ct$df_Satt[idx]), 1.0)
        tc <- qt(0.975, df = d)
        list(rep_id = rid, estimate = b, se = s, df = d, ci_lower = b - tc * s, ci_upper = b + tc * s, converged = TRUE)
      } else if (est_kind == "lme4_reml") {
        fml <- as.formula(paste0(y_col, " ~ ", rhs, " + (1 | ", cl_col, ")"))
        fit <- suppressMessages(suppressWarnings(lme4::lmer(fml, data = sub_df, REML = TRUE)))
        cf <- summary(fit)$coefficients
        idx <- which(rownames(cf) == focal)
        if (length(idx) == 0) idx <- 2L
        b <- as.numeric(cf[idx, "Estimate"])
        s <- as.numeric(cf[idx, "Std. Error"])
        g_cnt <- length(unique(sub_df[[cl_col]]))
        d <- max(as.numeric(g_cnt - 2L), 1.0)
        tc <- qt(0.975, df = d)
        list(rep_id = rid, estimate = b, se = s, df = d, ci_lower = b - tc * s, ci_upper = b + tc * s, converged = TRUE)
      } else if (est_kind == "lme4_cr2") {
        fml <- as.formula(paste0(y_col, " ~ ", rhs, " + (1 | ", cl_col, ")"))
        fit <- suppressMessages(suppressWarnings(lme4::lmer(fml, data = sub_df, REML = TRUE)))
        vc <- clubSandwich::vcovCR(fit, cluster = sub_df[[cl_col]], type = "CR2")
        ct <- clubSandwich::coef_test(fit, vcov = vc, test = "Satterthwaite")
        idx <- which(rownames(ct) == focal)
        if (length(idx) == 0) idx <- 2L
        b <- as.numeric(ct$beta[idx])
        s <- as.numeric(ct$SE[idx])
        d <- max(as.numeric(ct$df_Satt[idx]), 1.0)
        tc <- qt(0.975, df = d)
        list(rep_id = rid, estimate = b, se = s, df = d, ci_lower = b - tc * s, ci_upper = b + tc * s, converged = TRUE)
      } else if (est_kind == "survey_glm") {
        fml <- as.formula(paste(y_col, "~", rhs))
        ids_fml <- if (is.null(cl_col)) as.formula("~1") else as.formula(paste0("~", cl_col))
        st_fml <- if (is.null(st_col)) NULL else as.formula(paste0("~", st_col))
        wt_fml <- if (is.null(wt_col)) NULL else as.formula(paste0("~", wt_col))
        des <- survey::svydesign(ids = ids_fml, strata = st_fml, weights = wt_fml, data = sub_df, nest = !is.null(st_fml))
        fit <- survey::svyglm(fml, design = des)
        cf <- coef(fit)
        se_v <- survey::SE(fit)
        idx <- which(names(cf) == focal)
        if (length(idx) == 0) idx <- 2L
        b <- as.numeric(cf[idx])
        s <- as.numeric(se_v[idx])
        d <- max(as.numeric(survey::degf(des)) - length(preds), 1.0)
        tc <- qt(0.975, df = d)
        list(rep_id = rid, estimate = b, se = s, df = d, ci_lower = b - tc * s, ci_upper = b + tc * s, converged = TRUE)
      } else if (est_kind == "lavaan_sam_croon") {
        x_it <- as.character(unlist(input$x_items))
        y_it <- as.character(unlist(input$y_items))
        syn <- paste0(
          "eta_x =~ ", paste(x_it, collapse = " + "), "\n",
          "eta_y =~ ", paste(y_it, collapse = " + "), "\n",
          "eta_y ~ eta_x\n"
        )
        fit <- suppressWarnings(lavaan::sam(syn, data = sub_df, sam.method = "local"))
        pe <- lavaan::parameterEstimates(fit, ci = TRUE)
        rb <- pe[pe$lhs == "eta_y" & pe$op == "~" & pe$rhs == "eta_x", , drop = FALSE]
        b <- as.numeric(rb$est[1])
        s <- as.numeric(rb$se[1])
        list(rep_id = rid, estimate = b, se = s, df = nrow(sub_df) - 2.0, ci_lower = as.numeric(rb$ci.lower[1]), ci_upper = as.numeric(rb$ci.upper[1]), converged = !is.na(b) && !is.na(s))
      } else if (est_kind == "mice_barnard_rubin") {
        m_imp <- if (is.null(input$m_imputations)) 5L else max(2L, as.integer(input$m_imputations))
        keep_cols <- unique(c(y_col, preds))
        imp <- mice::mice(sub_df[, keep_cols, drop = FALSE], m = m_imp, maxit = 5L, seed = 42L + rid, printFlag = FALSE)
        fml_str <- paste(y_col, "~", rhs)
        fit <- with(imp, lm(as.formula(fml_str)))
        pl <- summary(mice::pool(fit))
        idx <- which(as.character(pl$term) == focal)
        if (length(idx) == 0) idx <- 2L
        b <- as.numeric(pl$estimate[idx])
        s <- as.numeric(pl$std.error[idx])
        d <- max(as.numeric(pl$df[idx]), 1.0)
        tc <- qt(0.975, df = d)
        list(rep_id = rid, estimate = b, se = s, df = d, ci_lower = b - tc * s, ci_upper = b + tc * s, converged = TRUE)
      } else {
        stop(paste("Unsupported CRAN batch estimator:", est_kind))
      }
    }, error = function(e) {
      list(rep_id = rid, estimate = NA_real_, se = NA_real_, df = NA_real_, ci_lower = NA_real_, ci_upper = NA_real_, converged = FALSE, error = conditionMessage(e))
    })
  }

  if (n_cores > 1L && .Platform$OS.type == "unix" && length(rep_splits) >= 4L) {
    draws <- parallel::mclapply(rep_splits, eval_one, mc.cores = min(n_cores, length(rep_splits)))
  } else {
    draws <- lapply(rep_splits, eval_one)
  }

  list(
    engine = paste0("CRAN_BATCH:", est_kind),
    version = pkg_ver,
    n_replications = length(draws),
    n_converged = sum(vapply(draws, function(x) isTRUE(x$converged), logical(1))),
    replications = unname(draws)
  )
}, error = function(e) {
  list(error = conditionMessage(e))
})

writeLines(jsonlite::toJSON(res, auto_unbox = TRUE, digits = 10, na = "null"), out_path)
