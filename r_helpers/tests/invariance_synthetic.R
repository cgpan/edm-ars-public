# r_helpers/tests/invariance_synthetic.R
#
# Offline regression test for the certified invariance ladder
# (r_helpers/invariance_ladder.R). It is run by scripts/r_preflight.py inside
# the pinned image (R 4.2.2, lavaan 0.6.14) before any psychometrics cell is
# evaluated, and it must fail loudly.
#
# Why this test exists: three delivered Phase 1d papers submitted an absent
# invariance analysis because the ladder failed on their real data with
# "missing value where TRUE/FALSE needed". Reproduced under the pinned
# environment, the cause was the configural step passing an EMPTY group.equal
# vector to lavaan 0.6.14 -- plus a do.call() quirk. The synthetic dataset
# below is a two-group, five-item ordinal scale that exercises exactly the
# paths the real data took (configural, metric, scalar, thresholds), and adds
# the two data hazards that were never covered by a test:
#   * an ordered item with a category that is EMPTY in one group;
#   * group-specific item missingness (a different pattern in each group).
# It also covers a metric break (must stop at configural), a scalar break
# (must stop at metric), a continuous/ML regression of the original crash,
# and degenerate items (all-NA and constant) that must be dropped, not fitted.
#
# Contract with scripts/r_preflight.py: exit status 0 iff every assertion
# passes, and the last stdout line is
#   PREFLIGHT_RESULT: {"test": "invariance_synthetic", "passed": true, ...}
# A non-zero exit or a missing PREFLIGHT_RESULT line is a preflight failure.

suppressMessages(library(jsonlite))

# --- locate the certified helper -------------------------------------------------
script_path <- function() {
  cargs <- commandArgs(trailingOnly = FALSE)
  hit <- grep("^--file=", cargs, value = TRUE)
  if (!length(hit)) return(NULL)
  sub("^--file=", "", hit[[1]])
}

helpers_dir <- function() {
  env <- Sys.getenv("EDM_ARS_R_HELPERS")
  if (nzchar(env) && dir.exists(env)) return(normalizePath(env))
  sp <- script_path()
  if (!is.null(sp)) {
    return(normalizePath(file.path(dirname(normalizePath(sp)), "..")))
  }
  stop("cannot locate r_helpers/: set EDM_ARS_R_HELPERS")
}

rscript_bin <- function() {
  exe <- if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript"
  file.path(R.home("bin"), exe)
}

run_ladder <- function(payload, label) {
  in_path <- tempfile(pattern = paste0(label, "_in_"), fileext = ".json")
  out_path <- tempfile(pattern = paste0(label, "_out_"), fileext = ".json")
  on.exit(unlink(c(in_path, out_path)), add = TRUE)
  writeLines(jsonlite::toJSON(payload, auto_unbox = TRUE, digits = NA,
                              na = "null", null = "null"), in_path)
  output <- suppressWarnings(system2(
    rscript_bin(),
    c("--vanilla", file.path(helpers_dir(), "invariance_ladder.R"),
      in_path, out_path),
    stdout = TRUE, stderr = TRUE
  ))
  exit_status <- attr(output, "status")
  if (!is.null(exit_status) && exit_status != 0L) {
    cat("helper stdout/stderr:\n", paste(output, collapse = "\n"), "\n")
    stop(paste0("invariance_ladder.R exited ", exit_status, " for ", label))
  }
  if (!file.exists(out_path)) {
    cat("helper stdout/stderr:\n", paste(output, collapse = "\n"), "\n")
    stop(paste0("invariance_ladder.R wrote no output JSON for ", label))
  }
  txt <- paste(readLines(out_path, warn = FALSE), collapse = "\n")
  jsonlite::fromJSON(txt, simplifyVector = FALSE)
}

# --- assertions ---------------------------------------------------------------
results <- list(passed = 0L, failed = 0L, failures = character(0))

check <- function(cond, msg) {
  ok <- isTRUE(cond)
  if (ok) {
    results$passed <<- results$passed + 1L
    cat("  ok:", msg, "\n")
  } else {
    results$failed <<- results$failed + 1L
    results$failures <<- c(results$failures, msg)
    cat("  FAIL:", msg, "\n")
  }
  invisible(ok)
}

check_close <- function(value, target, tolerance, msg) {
  ok <- is.numeric(value) && length(value) == 1 && is.finite(value) &&
    abs(value - target) <= tolerance
  check(ok, paste0(msg, " (got ", format(value), ", want ", target,
                   " +/- ", tolerance, ")"))
}

# --- synthetic data generator -------------------------------------------------
# One factor, five 4-category ordinal indicators. Both groups are generated
# from the same parameters unless a break is requested, so the invariant
# scenarios have a known answer (scalar holds).
sim_scale <- function(seed, n_per_group = 700,
                      loadings = c(0.80, 0.75, 0.70, 0.72, 0.78),
                      thresholds = c(-1.20, -0.30, 0.80),
                      metric_break_item = NULL, metric_break_size = 0.45,
                      scalar_break_item = NULL, scalar_break_size = 0.60) {
  set.seed(seed)
  n <- 2L * n_per_group
  group <- rep(c("A", "B"), each = n_per_group)
  eta <- rnorm(n)
  z <- matrix(NA_real_, nrow = n, ncol = length(loadings))
  for (j in seq_along(loadings)) {
    for (g in c("A", "B")) {
      idx <- group == g
      beta <- loadings[j]
      shift <- 0
      if (identical(g, "B") && identical(j, metric_break_item)) {
        beta <- loadings[j] - metric_break_size
      }
      if (identical(g, "B") && identical(j, scalar_break_item)) {
        shift <- scalar_break_size
      }
      z[idx, j] <- beta * eta[idx] + rnorm(sum(idx), 0, sqrt(1 - beta^2))
      z[idx, j] <- z[idx, j] + shift
    }
  }
  items <- list()
  for (j in seq_along(loadings)) {
    items[[paste0("X", j)]] <- as.integer(cut(z[, j], c(-Inf, thresholds, Inf)))
  }
  list(items = items, group = group)
}

model_string <- function(k = 5L) {
  paste0("F =~ ", paste(paste0("X", seq_len(k)), collapse = " + "))
}

payload_for <- function(sim, ordered = TRUE) {
  payload <- list(
    items = sim$items,
    group = sim$group,
    model = model_string(length(sim$items))
  )
  if (ordered) payload$ordered <- names(sim$items)
  payload
}

cat("== invariance_ladder synthetic regression test ==\n")
cat("R:", R.version.string, " lavaan:",
    as.character(packageVersion("lavaan")), "\n")

# ---------------------------------------------------------------------------
# 1. Invariant two-group ordinal scale WITH an empty category and group-
#    specific missingness: must reach scalar.
# ---------------------------------------------------------------------------
cat("\n[1] invariant scale, empty category in one group, group-specific missingness\n")
sim <- sim_scale(seed = 20261102L)
# empty category: group B never uses category 1 for item 3
b_idx <- sim$group == "B"
sim$items$X3[b_idx][sim$items$X3[b_idx] == 1L] <- 2L
# group-specific missingness: item 4 is 8% missing in A, item 2 is 12% in B
a_idx <- sim$group == "A"
sim$items$X4[a_idx][sample(sum(a_idx), size = round(0.08 * sum(a_idx)))] <- NA_real_
sim$items$X2[b_idx][sample(sum(b_idx), size = round(0.12 * sum(b_idx)))] <- NA_real_

res <- run_ladder(payload_for(sim), "invariant_ordinal")
check(res$status == "ok", paste0("status is ok, got ", res$status,
                                  " error=", res$error))
check(is.null(res$error), "no top-level error")
check(res$estimator == "WLSMV", "estimator is WLSMV (ordinal primary)")
check(length(res$steps) == 3L, "three ladder steps reported")
check(identical(names(res$steps), c("configural", "metric", "scalar")),
      "steps are configural/metric/scalar")
check(res$steps$configural$converged == TRUE, "configural converged")
check(res$steps$configural$holds == TRUE, "configural holds")
check(res$steps$metric$holds == TRUE, "metric holds")
check(res$steps$scalar$holds == TRUE, "scalar holds")
check(res$highest_level_held == "scalar", paste0(
  "highest_level_held is scalar, got ", res$highest_level_held))
check(is.null(res$stopped_at), "ladder did not stop early")
check(!is.null(res$collapsed_categories$X3),
      "the empty category was collapsed and recorded for X3")
collapsed <- res$collapsed_categories$X3
check(length(collapsed) >= 1L, "collapse mapping is non-empty")
check(any(vapply(collapsed, function(e) identical(e$from, 1L), logical(1))),
      "collapse mapping records original category 1")
check(res$n_analyzed == length(sim$group),
      paste0("n_analyzed equals the analysed rows (", length(sim$group), ")"))
check(res$n_dropped_missing_group == 0L, "no rows dropped for a missing group")
check(res$groups$A + res$groups$B == res$n_analyzed,
      "per-group counts sum to n_analyzed")
check(res$steps$metric$delta_cfi >= -0.01, "metric delta CFI within rule")
check(res$steps$scalar$delta_rmsea <= 0.015, "scalar delta RMSEA within rule")

# ---------------------------------------------------------------------------
# 2. Continuous/ML regression of the original production crash: the same two
#    groups, no ordered declaration. Must not raise, and must report the
#    ladder (this is the payload shape that produced "missing value where
#    TRUE/FALSE needed" under lavaan 0.6.14).
# ---------------------------------------------------------------------------
cat("\n[2] continuous (ML) two-group scale: original crash regression\n")
sim_cont <- sim_scale(seed = 20261103L)
sim_cont$items <- lapply(sim_cont$items, as.numeric)
res_ml <- run_ladder(payload_for(sim_cont, ordered = FALSE), "invariant_continuous")
check(res_ml$status == "ok", paste0("status is ok, got ", res_ml$status,
                                    " error=", res_ml$error))
check(is.null(res_ml$error), "no top-level error")
check(res_ml$estimator == "ML", "estimator is ML for continuous items")
check(res_ml$highest_level_held %in% c("configural", "metric", "scalar"),
      "a ladder level is reported")
check(!is.null(res_ml$steps$configural), "configural step is present")
check(res_ml$steps$configural$holds == TRUE, "configural holds")

# ---------------------------------------------------------------------------
# 3. Metric break: group B loads item 1 at 0.35 instead of 0.80. The ladder
#    must stop at configural.
# ---------------------------------------------------------------------------
cat("\n[3] metric break on item 1: must stop at configural\n")
sim_metric <- sim_scale(seed = 20261104L, metric_break_item = 1L)
res_metric <- run_ladder(payload_for(sim_metric), "metric_break")
check(res_metric$status == "ok", "status is ok (a break is a result, not an error)")
check(res_metric$steps$configural$holds == TRUE, "configural holds")
check(res_metric$steps$metric$holds == FALSE, "metric does not hold")
check(res_metric$highest_level_held == "configural", paste0(
  "highest_level_held is configural, got ", res_metric$highest_level_held))
check(res_metric$stopped_at == "metric", "ladder stopped at the metric step")
check(!is.null(res_metric$stop_reason), "stop_reason is recorded")

# ---------------------------------------------------------------------------
# 4. Scalar break: group B thresholds on item 2 shift by 0.60. Metric must
#    hold and scalar must fail.
# ---------------------------------------------------------------------------
cat("\n[4] scalar break on item 2: must stop at metric\n")
sim_scalar <- sim_scale(seed = 20261105L, scalar_break_item = 2L)
res_scalar <- run_ladder(payload_for(sim_scalar), "scalar_break")
check(res_scalar$status == "ok", "status is ok (a break is a result, not an error)")
check(res_scalar$steps$metric$holds == TRUE, "metric holds")
check(res_scalar$steps$scalar$holds == FALSE, "scalar does not hold")
check(res_scalar$highest_level_held == "metric", paste0(
  "highest_level_held is metric, got ", res_scalar$highest_level_held))
check(res_scalar$stopped_at == "scalar", "ladder stopped at the scalar step")

# ---------------------------------------------------------------------------
# 5. Degenerate indicators: an all-NA item and a constant item. Both must be
#    dropped and recorded; the model must be edited and still estimated.
# ---------------------------------------------------------------------------
cat("\n[5] degenerate items are dropped and the model is edited\n")
sim_degen <- sim_scale(seed = 20261102L)
sim_degen$items$X6 <- rep(NA_real_, length(sim_degen$group))
sim_degen$items$X7 <- rep(3, length(sim_degen$group))
res_degen <- run_ladder(payload_for(sim_degen), "degenerate_items")
check(res_degen$status == "ok", paste0("status is ok, got ", res_degen$status,
                                       " error=", res_degen$error))
check(is.null(res_degen$error), "no top-level error")
check(!is.null(res_degen$dropped_items$X6), "all-NA item X6 recorded as dropped")
check(!is.null(res_degen$dropped_items$X7), "constant item X7 recorded as dropped")
check(!grepl("X6", res_degen$fitted_model, fixed = TRUE),
      "dropped item X6 removed from the fitted model")
check(!grepl("X7", res_degen$fitted_model, fixed = TRUE),
      "dropped item X7 removed from the fitted model")
check(res_degen$highest_level_held == "scalar",
      "ladder still reaches scalar on the remaining items")

# ---------------------------------------------------------------------------
# 6. Unusable input is an error with a readable message, not a crash.
# ---------------------------------------------------------------------------
cat("\n[6] one-group input is a clear error\n")
sim_one <- sim_scale(seed = 20261102L, n_per_group = 100L)
sim_one$group <- rep("A", length(sim_one$group))
res_one <- run_ladder(payload_for(sim_one), "one_group")
check(res_one$status == "error", "status is error")
check(grepl("at least 2", res_one$error, fixed = TRUE),
      "error names the two-group requirement")

# --- summary ------------------------------------------------------------------
results$test <- "invariance_synthetic"
results$passed_flag <- results$failed == 0L
results$assertions <- results$passed + results$failed
cat("\n  assertions:", results$assertions, " passed:", results$passed,
    " failed:", results$failed, "\n")
cat("PREFLIGHT_RESULT:",
    jsonlite::toJSON(list(test = "invariance_synthetic",
                          passed = results$passed_flag,
                          assertions = results$assertions,
                          failures = as.list(results$failures)),
                     auto_unbox = TRUE, null = "null"),
    "\n")
if (!results$passed_flag) {
  stop(paste0("invariance_synthetic: ", results$failed, " assertion(s) failed: ",
              paste(results$failures, collapse = "; ")))
}
cat("invariance ladder synthetic test PASSED\n")
