# Certified helper: ordinal logistic-regression DIF (P5, lordif-style).
# Input JSON: {items: {col: [...integer categories...]}, group: [...],
#              purify_iters: 1}
# Per item: cumulative-logit models (MASS::polr, or binomial logit for K=2)
#   M0: item ~ rest-score
#   M1: item ~ rest-score + group          (uniform DIF)
#   M2: item ~ rest-score * group          (+ non-uniform DIF)
# LR tests M0 vs M2 (overall), M0 vs M1 (uniform), M1 vs M2 (non-uniform);
# effect size = McFadden pseudo-R2 change (M0 -> M2). Flag rule: p<.01
# AND deltaR2 >= .02. NOTE: Jodoin & Gierl's .035/.07 cutoffs assume
# Nagelkerke R2; McFadden runs smaller (calibration sim: true 0.9-logit
# DIF -> ~.033, null items <= .002), so .02/.05 are the McFadden-scaled
# moderate/large bands, held to hit-rate/false-positive standards by
# scripts/psychometric_gates.py::dif_gate.
# rest-score = total of OTHER items on complete-case frames, or mean of
# observed OTHER items (>= min_rest) on matrix-sampled / sparse item designs.

args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
out_path <- args[[2]]

res <- tryCatch({
  suppressMessages(library(MASS))
  dat <- as.data.frame(lapply(input$items, function(v) as.integer(v)))
  if (ncol(dat) < 2L) {
    stop("dif_ordinal.R requires at least 2 item columns")
  }
  grp_chr <- as.character(input$group)
  bad_grp <- !is.na(grp_chr) & (tolower(trimws(grp_chr)) %in% c("", "nan", "none", "na", "<na>"))
  grp_chr[bad_grp] <- NA_character_
  grp_clean <- factor(grp_chr)

  has_grp_and_any_item <- !is.na(grp_clean) & (rowSums(!is.na(dat)) > 0L)
  keep_complete <- !is.na(grp_clean) & (rowSums(is.na(dat)) == 0L)
  use_complete <- (
    sum(keep_complete) >= 30L
    && sum(keep_complete) >= 0.5 * sum(has_grp_and_any_item)
    && nlevels(droplevels(grp_clean[keep_complete])) >= 2L
  )

  mcfadden <- function(m, m0) 1 - (logLik(m) / logLik(m0))
  fit_dif_item <- function(it, y, rest_scaled, g_vec, polr_hess) {
    df0 <- data.frame(y = y, rest = rest_scaled, g = g_vec)
    if (nlevels(y) == 2L) {
      df0$y_bin <- as.integer(y) - 1L
      null_m <- suppressWarnings(stats::glm(y_bin ~ 1, data = df0, family = binomial("logit")))
      m0 <- suppressWarnings(stats::glm(y_bin ~ rest, data = df0, family = binomial("logit")))
      m1 <- suppressWarnings(stats::glm(y_bin ~ rest + g, data = df0, family = binomial("logit")))
      m2 <- suppressWarnings(stats::glm(y_bin ~ rest * g, data = df0, family = binomial("logit")))
    } else if (isTRUE(polr_hess)) {
      null_m <- MASS::polr(y ~ 1, data = df0, Hess = TRUE)
      m0 <- MASS::polr(y ~ rest, data = df0, Hess = TRUE)
      m1 <- MASS::polr(y ~ rest + g, data = df0, Hess = TRUE)
      m2 <- MASS::polr(y ~ rest * g, data = df0, Hess = TRUE)
    } else {
      null_m <- MASS::polr(y ~ 1, data = df0, Hess = FALSE)
      m0 <- MASS::polr(y ~ rest, data = df0, Hess = FALSE)
      m1 <- MASS::polr(y ~ rest + g, data = df0, Hess = FALSE)
      m2 <- MASS::polr(y ~ rest * g, data = df0, Hess = FALSE)
    }
    lr02 <- 2 * (logLik(m2) - logLik(m0))
    df02 <- attr(logLik(m2), "df") - attr(logLik(m0), "df")
    lr01 <- 2 * (logLik(m1) - logLik(m0))
    df01 <- attr(logLik(m1), "df") - attr(logLik(m0), "df")
    lr12 <- 2 * (logLik(m2) - logLik(m1))
    df12 <- attr(logLik(m2), "df") - attr(logLik(m1), "df")
    r2_0 <- as.numeric(mcfadden(m0, null_m))
    r2_2 <- as.numeric(mcfadden(m2, null_m))
    d_r2 <- r2_2 - r2_0
    p_overall <- pchisq(as.numeric(lr02), df02, lower.tail = FALSE)
    list(
      item = it,
      p_overall = p_overall,
      p_uniform = pchisq(as.numeric(lr01), df01, lower.tail = FALSE),
      p_nonuniform = pchisq(as.numeric(lr12), df12, lower.tail = FALSE),
      delta_pseudo_r2 = d_r2,
      flagged = (p_overall < 0.01) && (d_r2 >= 0.02),
      effect_size_label = if (d_r2 >= 0.05) "large" else if
        (d_r2 >= 0.02) "moderate" else "negligible"
    )
  }

  items <- names(dat)
  out <- list()

  if (use_complete) {
    dat_cc <- dat[keep_complete, , drop = FALSE]
    grp_cc <- droplevels(grp_clean[keep_complete])
    for (it in items) {
      y <- factor(dat_cc[[it]], ordered = TRUE)
      if (nlevels(y) < 2L) next
      rest <- rowSums(dat_cc[, setdiff(items, it), drop = FALSE])
      rest_sd <- stats::sd(rest)
      if (!is.finite(rest_sd) || rest_sd <= 0) next
      out[[it]] <- fit_dif_item(it, y, scale(rest)[, 1], grp_cc, TRUE)
    }
    if (length(out) == 0L) {
      stop("dif_ordinal.R: no item had enough observations, rest-score variance, and >=2 groups/categories to estimate ordinal logistic DIF")
    }
    list(
      items = unname(out),
      n = nrow(dat_cc),
      groups = as.list(table(grp_cc)),
      flag_rule = "p_overall < .01 AND McFadden delta pseudo-R2 >= .02 (moderate, McFadden-scaled)"
    )
  } else {
    min_rest <- min(3L, max(1L, ncol(dat) - 1L))
    used_any <- rep(FALSE, nrow(dat))
    for (it in items) {
      rest_mat <- dat[, setdiff(items, it), drop = FALSE]
      keep_it <- !is.na(grp_clean) & !is.na(dat[[it]]) & (rowSums(!is.na(rest_mat)) >= min_rest)
      if (sum(keep_it) < 30L) next
      y <- factor(dat[[it]][keep_it], ordered = TRUE)
      g_it <- droplevels(grp_clean[keep_it])
      if (nlevels(y) < 2L || nlevels(g_it) < 2L) next
      rest_raw <- rowMeans(rest_mat[keep_it, , drop = FALSE], na.rm = TRUE)
      rest_sd <- stats::sd(rest_raw)
      if (!is.finite(rest_sd) || rest_sd <= 0) next
      item_res <- tryCatch(
        fit_dif_item(it, y, scale(rest_raw)[, 1], g_it, FALSE),
        error = function(e) NULL
      )
      if (!is.null(item_res) && is.finite(item_res$p_overall) && is.finite(item_res$delta_pseudo_r2)) {
        item_res$n_used <- sum(keep_it)
        out[[it]] <- item_res
        used_any[keep_it] <- TRUE
      }
    }
    if (length(out) == 0L) {
      stop("dif_ordinal.R: no item had enough observations, rest-score variance, and >=2 groups/categories to estimate ordinal logistic DIF")
    }
    list(
      items = unname(out),
      n = sum(used_any),
      n_complete = sum(keep_complete),
      method = "available_rest_mean",
      groups = as.list(table(droplevels(grp_clean[used_any]))),
      flag_rule = "p_overall < .01 AND McFadden delta pseudo-R2 >= .02 (moderate, McFadden-scaled)"
    )
  }
}, error = function(e) list(error = conditionMessage(e)))

jsonlite::write_json(res, out_path, auto_unbox = TRUE, digits = 8, null = "null")
