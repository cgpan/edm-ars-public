# Certified helper: measurement invariance ladder via lavaan (P6).
# Input JSON: {items: {col: [...]}, group: [...], model: "lavaan string",
#              ordered: [item names] (optional; forces WLSMV),
#              weights: [...], cluster: [...],
#              min_group_n: int (default 2),
#              decision_rule: {configural_cfi_min, delta_cfi_min, delta_rmsea_max}}
# Fits configural -> metric (loadings equal) -> scalar (+ intercepts/thresholds
# equal). Decision rules (Cheung & Rensvold / Chen): a step HOLDS if
# delta CFI >= -0.01 AND delta RMSEA <= 0.015 vs the previous step; the
# configural step must converge and reach CFI >= 0.90.
# Output: per-step fit, deltas, holds flags, highest_level_held, plus input
# hygiene diagnostics (groups, dropped items, collapsed categories).
#
# Phase 1e fix (2026-11-02). The ladder used to fail in production with
# "missing value where TRUE/FALSE needed" in 3 delivered papers. Reproduced
# under the pinned R environment (R 4.2.2, lavaan 0.6.14, the versions the
# pipeline's software_versions.json reports): lavaan 0.6.14 raises that error
# when group.equal is PASSED but empty (character(0) or NULL), which is
# exactly how the configural step was fitted. It only works when the argument
# is omitted; host R 4.5.3 / lavaan 0.7.3 tolerate the empty vector, which is
# why the failure never appeared on a developer machine. Two consequences for
# this file:
#   * the configural call must omit group.equal entirely (see fit_step);
#   * do.call(lavaan::cfa, args) is also broken under 0.6.14 ("cannot coerce
#     type 'closure' to vector of type 'character'"): cfa() does
#     as.character(match.call()[[1]]) and do.call puts the closure there. The
#     fit call is built as a call whose head is the symbol lavaan::cfa.
# Phase 1e also hardens the ladder for real data:
#   * rows with a missing/blank/"nan" group label are dropped and counted;
#     fewer than 2 usable groups is a clear error, never an NA-in-if crash;
#   * groups with fewer than min_group_n rows are dropped and counted;
#   * items that are all-NA or constant (pooled or within a group) are dropped
#     and the model string is edited to match -- a scale that cannot support a
#     group comparison is reported, not silently fitted;
#   * ordered indicators with a category that is empty in some group have that
#     category collapsed into an adjacent one GLOBALLY (all groups), so the
#     threshold set is comparable; the mapping is recorded;
#   * weights/cluster arguments are subset with the rows actually analysed;
#   * a metric/scalar step that cannot be fitted or evaluated returns a
#     partial result ("status": "partial", "stopped_at", "stop_reason") with
#     the highest level that did hold, instead of a top-level error. A
#     configural failure is still a top-level error: nothing is estimable.
#
# The NA-in-if class is gone because every condition is guarded with
# isTRUE()/is.na() before it is used in an if.

args <- commandArgs(trailingOnly = TRUE)

write_result <- function(res) {
  if (length(args) < 2 || is.na(args[[2]]) || !nzchar(args[[2]])) {
    stop("usage: invariance_ladder.R <input.json> <output.json>")
  }
  jsonlite::write_json(res, args[[2]], auto_unbox = TRUE, digits = 8,
                       null = "null", na = "null")
}

abort <- function(msg, extra = list()) {
  write_result(c(list(status = "error", error = msg), extra))
  quit(save = "no", status = 0L)
}

# A group label is missing when it is NA, blank, or one of the string forms a
# CSV/JSON round trip produces for a missing value.
is_missing_group <- function(x) {
  x <- as.character(x)
  is.na(x) | trimws(x) == "" |
    tolower(trimws(x)) %in% c("nan", "none", "na", "<na>")
}

main <- function() {
  suppressMessages(library(lavaan))
  if (length(args) < 2) abort("usage: invariance_ladder.R <input.json> <output.json>")
  input <- tryCatch(jsonlite::fromJSON(args[[1]]), error = function(e) NULL)
  if (is.null(input) || !is.list(input)) abort("could not read the input JSON")
  if (is.null(input$items) || !length(input$items)) {
    abort("payload has no 'items' object")
  }
  if (is.null(input$model) || !is.character(input$model) ||
      length(input$model) != 1 || !nzchar(trimws(input$model))) {
    abort("payload needs a non-empty 'model' lavaan string")
  }

  items <- input$items
  if (is.data.frame(items)) items <- as.list(items)
  item_names <- names(items)
  if (is.null(item_names) || any(!nzchar(item_names))) {
    abort("'items' must be a named object of item -> values arrays")
  }
  n_rows <- length(items[[1]])
  if (is.null(n_rows) || n_rows < 1) abort("items arrays are empty")
  bad_len <- item_names[vapply(items, length, integer(1)) != n_rows]
  if (length(bad_len)) {
    abort(paste0("item arrays have different lengths: ",
                 paste(bad_len, collapse = ", ")))
  }

  # --- grouping -----------------------------------------------------------
  if (is.null(input$group)) abort("payload needs a 'group' array")
  if (length(input$group) != n_rows) {
    abort(paste0("'group' has length ", length(input$group),
                 " but items have ", n_rows, " rows"))
  }
  group_raw <- as.character(input$group)
  group_missing <- is_missing_group(group_raw)
  n_dropped_missing_group <- sum(group_missing)
  keep <- which(!group_missing)
  if (!length(keep)) abort("every row has a missing grouping value", list(
    n_dropped_missing_group = n_dropped_missing_group))
  group_kept <- group_raw[keep]
  group_counts <- table(group_kept)
  if (length(group_counts) < 2) {
    abort(paste0("invariance ladder needs at least 2 non-missing groups; got ",
                 length(group_counts), " after dropping ",
                 n_dropped_missing_group, " row(s) with a missing grouping value"),
          list(n_dropped_missing_group = n_dropped_missing_group,
               group_counts = as.list(group_counts)))
  }

  min_group_n <- if (is.null(input$min_group_n)) 2L else as.integer(input$min_group_n)
  if (is.na(min_group_n) || min_group_n < 2L) min_group_n <- 2L
  small_groups <- names(group_counts)[group_counts < min_group_n]
  dropped_groups <- list()
  if (length(small_groups)) {
    for (g in small_groups) {
      dropped_groups[[g]] <- as.integer(group_counts[[g]])
    }
    keep <- keep[!group_kept %in% small_groups]
    group_kept <- group_raw[keep]
    group_counts <- table(group_kept)
    if (length(group_counts) < 2) {
      abort(paste0("fewer than 2 groups remain after dropping groups with ",
                   "n < ", min_group_n),
            list(dropped_groups = dropped_groups,
                 group_counts = as.list(group_counts)))
    }
  }

  dat <- as.data.frame(lapply(items, function(v) as.numeric(v)),
                       stringsAsFactors = FALSE)
  names(dat) <- item_names
  dat <- dat[keep, , drop = FALSE]
  rownames(dat) <- NULL
  dat$.group <- as.character(group_kept)
  n_analyzed <- nrow(dat)
  group_counts <- table(dat$.group)

  warnings <- character(0)

  # --- optional design arguments (subset to the rows being analysed) ------
  weights <- NULL
  if (!is.null(input$weights)) {
    if (length(input$weights) != n_rows) {
      abort(paste0("'weights' has length ", length(input$weights),
                   " but items have ", n_rows, " rows"))
    }
    weights <- as.numeric(input$weights[keep])
    na_w <- is.na(weights)
    if (any(na_w)) {
      warnings <- c(warnings, paste0("dropped ", sum(na_w),
                                     " row(s) with a missing sampling weight"))
      dat <- dat[!na_w, , drop = FALSE]
      weights <- weights[!na_w]
      n_analyzed <- nrow(dat)
      group_counts <- table(dat$.group)
      if (length(group_counts) < 2) {
        abort("fewer than 2 groups remain after dropping rows with a missing weight")
      }
    }
  }
  cluster <- NULL
  cluster_arg <- NULL
  if (!is.null(input$cluster)) {
    if (length(input$cluster) != n_rows) {
      abort(paste0("'cluster' has length ", length(input$cluster),
                   " but items have ", n_rows, " rows"))
    }
    cluster <- as.character(input$cluster)[keep]
    if (!is.null(weights)) {
      # weights had already dropped rows; drop the same ones from the cluster id
      drop_w <- which(is.na(as.numeric(input$weights)) & seq_along(input$weights) <= n_rows)
      if (length(drop_w)) cluster <- as.character(input$cluster)[-drop_w]
    }
    dat$.cluster_id <- cluster
    cluster_arg <- ".cluster_id"
  }

  ordered_items <- character(0)
  if (!is.null(input$ordered)) {
    requested <- unlist(input$ordered, use.names = FALSE)
    ordered_items <- intersect(as.character(requested), names(dat))
    unknown_ordered <- setdiff(as.character(requested), names(dat))
    if (length(unknown_ordered)) {
      warnings <- c(warnings, paste0(
        "ignored ordered item name(s) not present in 'items': ",
        paste(unknown_ordered, collapse = ", ")))
    }
  }

  # --- item hygiene -------------------------------------------------------
  # An item that is all-NA or constant (pooled, or inside any analysed group)
  # cannot support a group comparison. Drop it, record why, and remove it from
  # the model so the fit is of a model the data can actually estimate.
  dropped_items <- list()
  item_cols <- setdiff(names(dat), c(".group", ".cluster_id"))
  for (nm in item_cols) {
    v <- dat[[nm]]
    reason <- NULL
    obs <- v[!is.na(v)]
    if (!length(obs)) {
      reason <- "all values missing"
    } else if (length(unique(obs)) < 2) {
      reason <- "constant (single observed value)"
    } else {
      for (g in names(group_counts)) {
        gv <- v[dat$.group == g & !is.na(v)]
        if (length(gv) && length(unique(gv)) < 2) {
          reason <- paste0("constant within group ", g)
          break
        }
      }
    }
    if (!is.null(reason)) {
      dropped_items[[nm]] <- reason
    }
  }
  dropped_names <- names(dropped_items)
  if (length(dropped_names)) {
    dat[dropped_names] <- NULL
    ordered_items <- setdiff(ordered_items, dropped_names)
  }
  if (!length(setdiff(names(dat), c(".group", ".cluster_id")))) {
    abort("every item was dropped as degenerate",
          list(dropped_items = dropped_items, group_counts = as.list(group_counts)))
  }

  # --- collapse ordered categories that are empty in some group ----------
  # lavaan refuses to fit (0.6.14) when an ordered indicator has a category
  # that is empty in any group. Collapse the empty category into an adjacent
  # observed one in ALL groups so every group has the same threshold set; the
  # original -> collapsed mapping is reported so the cost of the collapse is
  # visible to the reader.
  collapsed_categories <- list()
  for (nm in ordered_items) {
    v <- dat[[nm]]
    map_from <- c()
    map_to <- c()
    guard <- 0L
    repeat {
      guard <- guard + 1L
      if (guard > 20L) abort(paste0("category collapse did not converge for item ", nm))
      cats <- sort(unique(v[!is.na(v)]))
      if (length(cats) < 2) break
      present <- lapply(names(group_counts), function(g) {
        unique(v[dat$.group == g & !is.na(v)])
      })
      all_present <- Reduce(intersect, present)
      missing_cat <- setdiff(cats, all_present)
      if (!length(missing_cat)) break
      c_missing <- missing_cat[[1]]
      lower <- cats[cats < c_missing]
      upper <- cats[cats > c_missing]
      if (length(lower)) {
        target <- max(lower)
      } else if (length(upper)) {
        target <- min(upper)
      } else {
        break
      }
      v[!is.na(v) & v == c_missing] <- target
      map_from <- c(map_from, c_missing)
      map_to <- c(map_to, target)
      # remap earlier collapsed originals that pointed at c_missing
      if (length(map_from) > 1L) {
        for (i in seq_len(length(map_to) - 1L)) {
          if (identical(map_to[[i]], c_missing)) map_to[[i]] <- target
        }
      }
    }
    if (length(map_from)) {
      dat[[nm]] <- v
      collapsed_categories[[nm]] <- Map(function(f, t) list(from = f, to = t),
                                        as.list(map_from), as.list(map_to))
    }
  }

  # --- ordered factors + estimator ---------------------------------------
  if (length(ordered_items)) {
    dat[ordered_items] <- lapply(dat[ordered_items], as.ordered)
  }
  estimator <- if (length(ordered_items)) "WLSMV" else "ML"
  missing_arg <- if (length(ordered_items)) "pairwise" else "fiml"

  # --- model string, edited for any dropped item -------------------------
  model_used <- input$model
  if (length(dropped_names)) {
    lines <- strsplit(input$model, "\n", fixed = TRUE)[[1]]
    out_lines <- character(0)
    for (line in lines) {
      if (!grepl("=~", line, fixed = TRUE)) {
        hits <- dropped_names[vapply(dropped_names,
                                     function(d) grepl(d, line, fixed = TRUE),
                                     logical(1))]
        if (length(hits)) {
          abort(paste0("cannot safely edit a non-measurement model line that ",
                       "mentions a dropped item (", paste(hits, collapse = ", "),
                       "): ", trimws(line)),
                list(dropped_items = dropped_items))
        }
        if (nzchar(trimws(line))) out_lines <- c(out_lines, line)
        next
      }
      parts <- strsplit(line, "=~", fixed = TRUE)[[1]]
      lhs <- trimws(parts[[1]])
      rhs <- paste(parts[-1], collapse = "=~")
      terms <- trimws(strsplit(rhs, "+", fixed = TRUE)[[1]])
      term_item <- function(term) {
        pieces <- strsplit(term, "*", fixed = TRUE)[[1]]
        trimws(pieces[[length(pieces)]])
      }
      terms <- terms[nzchar(terms)]
      kept_terms <- terms[!vapply(terms, function(t) term_item(t) %in% dropped_names,
                                  logical(1))]
      if (length(kept_terms) < 2) {
        abort(paste0("factor '", lhs, "' has fewer than 2 estimable indicators ",
                     "after dropping degenerate item(s): ",
                     paste(dropped_names, collapse = ", ")),
              list(dropped_items = dropped_items))
      }
      out_lines <- c(out_lines, paste0(lhs, " =~ ", paste(kept_terms, collapse = " + ")))
    }
    model_used <- paste(out_lines, collapse = "\n")
    warnings <- c(warnings, paste0(
      "dropped degenerate item(s) and edited the model: ",
      paste(dropped_names, collapse = ", ")))
  }

  rule <- list(configural_cfi_min = 0.90,
               delta_cfi_min = -0.01,
               delta_rmsea_max = 0.015)
  if (!is.null(input$decision_rule) && is.list(input$decision_rule)) {
    for (key in names(rule)) {
      if (!is.null(input$decision_rule[[key]])) {
        rule[[key]] <- as.numeric(input$decision_rule[[key]])
      }
    }
  }

  # --- ladder -------------------------------------------------------------
  # The fit call is a call whose head is the symbol lavaan::cfa. do.call() and
  # an empty group.equal are both broken under lavaan 0.6.14 (see header).
  fit_step <- function(group_equal) {
    call_args <- list(
      model = model_used,
      data = dat,
      group = ".group",
      estimator = estimator,
      missing = missing_arg,
      std.lv = FALSE
    )
    if (length(group_equal)) call_args$group.equal <- group_equal
    if (length(ordered_items)) call_args$ordered <- ordered_items
    if (!is.null(weights)) call_args$sampling.weights <- weights
    if (!is.null(cluster_arg)) call_args$cluster <- cluster_arg
    eval(as.call(c(list(quote(lavaan::cfa)), call_args)))
  }

  step_spec <- list(
    configural = character(0),
    metric = "loadings",
    scalar = c("loadings", if (length(ordered_items)) "thresholds" else "intercepts")
  )
  out <- list()
  prev_fit <- NULL
  highest <- "none"
  stopped_at <- NULL
  stop_reason <- NULL
  status <- "ok"

  for (nm in names(step_spec)) {
    fit <- tryCatch(fit_step(step_spec[[nm]]), error = function(e) e)
    if (inherits(fit, "error")) {
      if (nm == "configural") {
        abort(paste0("the configural model could not be fitted: ",
                     conditionMessage(fit)),
              list(dropped_items = dropped_items,
                   collapsed_categories = collapsed_categories,
                   n_analyzed = n_analyzed,
                   groups = as.list(group_counts),
                   estimator = estimator))
      }
      out[[nm]] <- list(status = "error", error = conditionMessage(fit))
      status <- "partial"
      stopped_at <- nm
      stop_reason <- paste0(nm, " model could not be fitted: ",
                            conditionMessage(fit))
      break
    }

    fm <- tryCatch(lavaan::fitMeasures(
      fit, c("cfi", "tli", "rmsea", "srmr", "chisq", "df", "pvalue")),
      error = function(e) e)
    if (inherits(fm, "error")) {
      out[[nm]] <- list(status = "error",
                        error = paste0("fit measures: ", conditionMessage(fm)))
      status <- "partial"
      stopped_at <- nm
      stop_reason <- paste0(nm, " fit measures could not be read: ",
                            conditionMessage(fm))
      break
    }
    converged <- isTRUE(lavaan::lavInspect(fit, "converged"))
    entry <- list(fit = as.list(fm), converged = converged, status = "ok")
    holds <- NA

    if (is.null(prev_fit)) {
      cfi <- fm[["cfi"]]
      if (!is.finite(cfi)) {
        entry$reason <- "CFI is not available (NA); the configural fit cannot be evaluated"
        status <- "partial"
        stopped_at <- nm
        stop_reason <- entry$reason
      } else if (!converged) {
        entry$reason <- "the configural model did not converge"
        holds <- FALSE
        status <- "partial"
        stopped_at <- nm
        stop_reason <- entry$reason
      } else {
        holds <- cfi >= rule$configural_cfi_min
        if (!isTRUE(holds)) {
          # A poor configural fit is a ladder RESULT (level held: none), not a
          # failed computation; only non-convergence / NA / fit errors are
          # "partial".
          entry$reason <- paste0("configural CFI ", round(cfi, 4),
                                 " < ", rule$configural_cfi_min)
          stopped_at <- nm
          stop_reason <- entry$reason
        }
      }
    } else {
      d_cfi <- fm[["cfi"]] - prev_fit[["cfi"]]
      d_rmsea <- fm[["rmsea"]] - prev_fit[["rmsea"]]
      entry$delta_cfi <- d_cfi
      entry$delta_rmsea <- d_rmsea
      if (!is.finite(d_cfi) || !is.finite(d_rmsea)) {
        entry$reason <- "delta CFI or delta RMSEA is not available (NA)"
        status <- "partial"
        stopped_at <- nm
        stop_reason <- paste0(nm, ": ", entry$reason)
      } else if (!converged) {
        entry$reason <- paste0("the ", nm, " model did not converge")
        holds <- FALSE
        status <- "partial"
        stopped_at <- nm
        stop_reason <- entry$reason
      } else {
        holds <- (d_cfi >= rule$delta_cfi_min) &&
          (d_rmsea <= rule$delta_rmsea_max)
        if (!isTRUE(holds)) {
          # A step that does not hold is the ladder's answer: stop here and
          # report the highest level that did hold (status stays "ok").
          stopped_at <- nm
          stop_reason <- paste0(
            "the ", nm, " step did not hold: delta CFI = ", round(d_cfi, 4),
            " (min ", rule$delta_cfi_min, "), delta RMSEA = ",
            round(d_rmsea, 4), " (max ", rule$delta_rmsea_max, ")")
        }
      }
    }
    entry$holds <- if (is.na(holds)) NULL else holds
    out[[nm]] <- entry

    if (isTRUE(holds)) {
      highest <- nm
    } else {
      break
    }
    prev_fit <- fm
  }

  list(
    status = status,
    estimator = estimator,
    missing = missing_arg,
    ordered_items = if (length(ordered_items)) as.list(ordered_items) else NULL,
    weights_applied = !is.null(weights),
    cluster_applied = !is.null(cluster_arg),
    steps = out,
    highest_level_held = highest,
    stopped_at = stopped_at,
    stop_reason = stop_reason,
    decision_rule = paste0(
      "holds iff delta CFI >= ", rule$delta_cfi_min, " and delta RMSEA <= ",
      rule$delta_rmsea_max, " (Chen 2007); configural requires convergence and CFI >= ",
      rule$configural_cfi_min),
    groups = as.list(group_counts),
    n_analyzed = n_analyzed,
    n_dropped_missing_group = n_dropped_missing_group,
    dropped_groups = if (length(dropped_groups)) dropped_groups else NULL,
    dropped_items = if (length(dropped_items)) dropped_items else NULL,
    collapsed_categories = if (length(collapsed_categories)) collapsed_categories else NULL,
    fitted_model = model_used,
    warnings = if (length(warnings)) as.list(warnings) else NULL
  )
}

res <- tryCatch(main(), error = function(e) {
  list(status = "error", error = conditionMessage(e))
})
write_result(res)
