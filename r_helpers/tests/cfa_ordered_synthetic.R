# r_helpers/tests/cfa_ordered_synthetic.R
#
# Offline smoke test for the certified single-group CFA helper
# (r_helpers/cfa_fit.R). Run by scripts/r_preflight.py in the pinned image.
#
# Why: the approved Phase 1e psychometric revision makes ordinal CFA with
# WLSMV the primary arm and MLR the labelled sensitivity. cfa_fit.R accepted an
# "ordered" payload but the variable it used was also named 'ordered', which
# shadows the base ordered() constructor inside lapply(); the ordinal branch
# therefore errored instead of fitting WLSMV. This test exercises the WLSMV
# branch (and the MLR branch) offline.
#
# Contract with scripts/r_preflight.py: exit status 0 iff every assertion
# passes, last stdout line PREFLIGHT_RESULT: {...}.

suppressMessages(library(jsonlite))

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

run_helper <- function(script, payload, label) {
  in_path <- tempfile(pattern = paste0(label, "_in_"), fileext = ".json")
  out_path <- tempfile(pattern = paste0(label, "_out_"), fileext = ".json")
  on.exit(unlink(c(in_path, out_path)), add = TRUE)
  writeLines(jsonlite::toJSON(payload, auto_unbox = TRUE, digits = NA,
                              na = "null", null = "null"), in_path)
  output <- suppressWarnings(system2(
    rscript_bin(),
    c("--vanilla", file.path(helpers_dir(), script), in_path, out_path),
    stdout = TRUE, stderr = TRUE
  ))
  exit_status <- attr(output, "status")
  if (!is.null(exit_status) && exit_status != 0L) {
    cat("helper stdout/stderr:\n", paste(output, collapse = "\n"), "\n")
    stop(paste0(script, " exited ", exit_status, " for ", label))
  }
  if (!file.exists(out_path)) {
    cat("helper stdout/stderr:\n", paste(output, collapse = "\n"), "\n")
    stop(paste0(script, " wrote no output JSON for ", label))
  }
  jsonlite::fromJSON(paste(readLines(out_path, warn = FALSE), collapse = "\n"),
                     simplifyVector = FALSE)
}

results <- list(passed = 0L, failed = 0L, failures = character(0))
check <- function(cond, msg) {
  if (isTRUE(cond)) {
    results$passed <<- results$passed + 1L
    cat("  ok:", msg, "\n")
  } else {
    results$failed <<- results$failed + 1L
    results$failures <<- c(results$failures, msg)
    cat("  FAIL:", msg, "\n")
  }
  invisible(NULL)
}

# One factor, five 4-category ordinal indicators, n = 800.
set.seed(20261106L)
n <- 800L
eta <- rnorm(n)
loadings <- c(0.80, 0.75, 0.70, 0.72, 0.78)
items <- list()
for (j in seq_along(loadings)) {
  z <- loadings[j] * eta + rnorm(n, 0, sqrt(1 - loadings[j]^2))
  items[[paste0("X", j)]] <- as.integer(cut(z, c(-Inf, -1.2, -0.3, 0.8, Inf)))
}
model <- paste0("F =~ ", paste(paste0("X", seq_along(loadings)), collapse = " + "))
base_payload <- list(items = items, model = model)

cat("== cfa_fit synthetic smoke test ==\n")
cat("R:", R.version.string, " lavaan:",
    as.character(packageVersion("lavaan")), "\n")

cat("\n[1] ordinal indicators (WLSMV primary arm)\n")
res_ord <- run_helper("cfa_fit.R", c(base_payload, list(
  ordered = names(items), std_lv = TRUE)), "cfa_ordered")
check(is.null(res_ord$error), paste0("no error, got ", res_ord$error))
check(res_ord$estimator == "WLSMV", paste0(
  "the helper reports the WLSMV estimator, got ", res_ord$estimator))
check(res_ord$converged == TRUE, "converged")
check(is.numeric(res_ord$fit$cfi), "CFI is reported")
check(is.numeric(res_ord$fit$rmsea), "RMSEA is reported")
check(length(res_ord$loadings) == 5L, "five standardized loadings reported")
check(res_ord$n == 800L, paste0("n is 800, got ", res_ord$n))

cat("\n[2] continuous indicators (MLR labelled sensitivity)\n")
res_ml <- run_helper("cfa_fit.R", base_payload, "cfa_continuous")
check(is.null(res_ml$error), paste0("no error, got ", res_ml$error))
check(res_ml$estimator == "MLR", paste0(
  "the helper reports the MLR estimator, got ", res_ml$estimator))
check(res_ml$converged == TRUE, "converged")
check(is.numeric(res_ml$fit$cfi), "CFI is reported")
check(length(res_ml$loadings) == 5L, "five standardized loadings reported")

# The ordinal fit must actually use the ordinal machinery: a WLSMV fit on
# these data has a scaled chi-square attribute; assert the fit is not the
# identical continuous fit (the pre-fix code silently ignored ordered).
if (!is.null(res_ord$fit$chisq) && !is.null(res_ml$fit$chisq)) {
  check(!identical(res_ord$fit$chisq, res_ml$fit$chisq),
        "ordinal fit differs from the continuous fit (ordered was applied)")
}

results$test <- "cfa_ordered_synthetic"
results$passed_flag <- results$failed == 0L
results$assertions <- results$passed + results$failed
cat("\n  assertions:", results$assertions, " passed:", results$passed,
    " failed:", results$failed, "\n")
cat("PREFLIGHT_RESULT:",
    jsonlite::toJSON(list(test = "cfa_ordered_synthetic",
                          passed = results$passed_flag,
                          assertions = results$assertions,
                          failures = as.list(results$failures)),
                     auto_unbox = TRUE, null = "null"),
    "\n")
if (!results$passed_flag) {
  stop(paste0("cfa_ordered_synthetic: ", results$failed,
              " assertion(s) failed: ", paste(results$failures, collapse = "; ")))
}
cat("cfa_fit synthetic test PASSED\n")
