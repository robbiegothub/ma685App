# dx_analysis.R -- analysis of the primary multi-class task dx_check (docs/run_outputs.md, v2):
# patient-cluster bootstrap comparison, support_prob reliability, agreement levels, per-class
# metrics, confusion matrix, top-k accuracy, subgroups and the clean-vs-messy comparison.
# Point metrics live in dx_metrics.R. R never refits a model.

DX_GRID_LEVELS <- c("clean->clean", "messy->messy", "clean->messy")
DX_GRID_LABELS <- c("clean->clean" = "train clean, test clean", "messy->messy" = "train messy, test messy",
                    "clean->messy" = "train clean, test messy")
# metrics that also get a paired messy - clean bootstrap delta
DX_DELTA_METRICS <- c("macro_auroc", "log_loss", "ece", "top1_acc", "top3_acc", "agreement_auroc",
                      "alert_rate_when_correct", "flag_rate_when_incorrect")

# ---- cells: one (model, split, data_variant) block with its probability matrix ---------------------

# Returns a named list ("model|split|variant") of list(model, split, variant, d, P, y) where d holds the
# prediction rows, P the n x K class-probability matrix (columns = dx$classes) aligned with d, and
# y the true-class column index. Rows without class probabilities are dropped with a warning.
dx_cells <- function(dx) {
  p <- dx$predictions
  cp <- dx$class_probs
  classes <- dx$classes
  K <- length(classes)
  key_p <- paste(p$model, p$split, p$data_variant, sep = "|")
  key_cp <- paste(cp$model, cp$split, cp$data_variant, sep = "|")
  cp_rows <- split(seq_len(nrow(cp)), key_cp)
  out <- list()
  for (k in unique(key_p)) {
    d <- p[key_p == k, , drop = FALSE]
    d <- d[order(d$patient_id, d$encounter_id), , drop = FALSE]
    rownames(d) <- NULL
    P <- matrix(NA_real_, nrow(d), K, dimnames = list(NULL, classes))
    rows <- cp_rows[[k]]
    if (!is.null(rows)) {
      i <- match(cp$encounter_id[rows], d$encounter_id)
      j <- match(cp$class[rows], classes)
      ok <- !is.na(i) & !is.na(j)
      P[cbind(i[ok], j[ok])] <- cp$prob[rows][ok]
    }
    has <- rowSums(!is.na(P)) > 0
    if (any(!has)) {
      warning(sprintf("dx_check %s: %d prediction rows have no class_probs and are dropped.", k,
                      sum(!has)), call. = FALSE)
      d <- d[has, , drop = FALSE]
      P <- P[has, , drop = FALSE]
    }
    P[is.na(P)] <- 0
    parts <- strsplit(k, "|", fixed = TRUE)[[1]]
    out[[k]] <- list(model = parts[1], split = parts[2], variant = parts[3], d = d, P = P,
                     y = match(d$true_class, classes))
  }
  # canonical order: variant, split, model
  ord <- order(match(vapply(out, `[[`, "", "variant"), DATA_VARIANTS),
               match(vapply(out, `[[`, "", "split"), SPLITS),
               match(vapply(out, `[[`, "", "model"), model_levels(names(MODEL_COLORS))))
  out[ord]
}

cell_select <- function(cells, split = NULL, variant = NULL, model = NULL) {
  keep <- vapply(cells, function(c) (is.null(split) || c$split %in% split) &&
                   (is.null(variant) || c$variant %in% variant) &&
                   (is.null(model) || c$model %in% model), logical(1))
  cells[keep]
}

cell_metrics <- function(c, idx = NULL) {
  if (is.null(idx)) idx <- seq_len(nrow(c$d))
  d <- c$d
  dx_core_metrics(c$y[idx], c$P[idx, , drop = FALSE], d$support_prob[idx], d$initial_correct[idx],
                  d$agreement_level[idx])
}

# Consistency of the stored columns with the probabilities / thresholds (sanity check table).
dx_consistency <- function(cells, thresholds = NULL, warn_below = 0.6) {
  purrr::map_dfr(cells, function(c) {
    d <- c$d
    argmax <- colnames(c$P)[max.col(c$P, ties.method = "first")]
    p_prop <- c$P[cbind(seq_len(nrow(d)), match(d$proposed_class, colnames(c$P)))]
    lvl_mismatch <- NA_integer_
    lvl_mismatch_complete <- NA_integer_
    if (!is.null(thresholds) && c$model %in% thresholds$model) {
      th <- thresholds[thresholds$model == c$model, ]
      implied <- level_from_thresholds(d$support_prob, th$well_supported, th$uncertain)
      mm <- !is.na(implied) & implied != d$agreement_level
      lvl_mismatch <- sum(mm)
      lvl_mismatch_complete <- sum(mm & !is.na(d$completeness) & d$completeness >= warn_below)
    }
    data.frame(model = c$model, split = c$split, data_variant = c$variant, n = nrow(d),
               n_patients = length(unique(d$patient_id)),
               n_out_of_scope = sum(d$proposed_class == OUT_OF_SCOPE),
               initial_correct_rate = mean(d$initial_correct),
               pred_class_mismatch = sum(argmax != d$pred_class),
               support_prob_max_abs_diff = suppressWarnings(max(abs(p_prop - d$support_prob), na.rm = TRUE)),
               level_mismatch_vs_thresholds = lvl_mismatch,
               level_mismatch_complete_charts = lvl_mismatch_complete,
               stringsAsFactors = FALSE)
  })
}

# ---- bootstrap comparison -----------------------------------------------------------------------

# Patient-cluster bootstrap over all cells of one split at once: each resample draws patients with
# replacement and takes all of their index events in every (model, variant) cell, so differences
# between models and between data variants are paired.
dx_bootstrap_split <- function(cells, B = 500, seed = NULL, conf = 0.95,
                               delta_metrics = DX_DELTA_METRICS) {
  pids <- sort(unique(unlist(lapply(cells, function(c) c$d$patient_id), use.names = FALSE)))
  by_pat <- lapply(cells, function(c) split(seq_len(nrow(c$d)), factor(c$d$patient_id, levels = pids)))
  models <- unique(vapply(cells, `[[`, "", "model"))
  variants <- unique(vapply(cells, `[[`, "", "variant"))
  key <- function(c) paste(c$model, c$variant, sep = "|")
  ck <- vapply(cells, key, "")
  stat_all <- function(idx_list) {
    vals <- lapply(seq_along(cells), function(i) cell_metrics(cells[[i]], idx_list[[i]]))
    out <- unlist(lapply(seq_along(cells), function(i) {
      stats::setNames(vals[[i]], paste(ck[i], names(vals[[i]]), sep = "|"))
    }))
    if (all(c("clean", "messy") %in% variants)) {
      for (m in models) {
        a <- paste(m, "clean", delta_metrics, sep = "|")
        b <- paste(m, "messy", delta_metrics, sep = "|")
        if (all(c(a, b) %in% names(out))) {
          out[paste(m, "messy_minus_clean", delta_metrics, sep = "|")] <- out[b] - out[a]
        }
      }
    }
    out
  }
  est <- stat_all(lapply(cells, function(c) seq_len(nrow(c$d))))
  if (!is.null(seed)) set.seed(seed)
  boot <- matrix(NA_real_, B, length(est), dimnames = list(NULL, names(est)))
  np <- length(pids)
  for (b in seq_len(B)) {
    s <- sample.int(np, np, replace = TRUE)
    idx <- lapply(by_pat, function(bp) unlist(bp[s], use.names = FALSE))
    v <- stat_all(idx)
    boot[b, names(v)] <- v
  }
  alpha <- (1 - conf) / 2
  q <- function(x, pr) if (all(is.na(x))) NA_real_ else
    stats::quantile(x, pr, na.rm = TRUE, names = FALSE, type = 7)
  parts <- strsplit(names(est), "|", fixed = TRUE)
  data.frame(model = vapply(parts, `[`, "", 1), data_variant = vapply(parts, `[`, "", 2),
             metric = vapply(parts, `[`, "", 3), estimate = unname(est),
             lo = apply(boot, 2, q, pr = alpha), hi = apply(boot, 2, q, pr = 1 - alpha),
             se = apply(boot, 2, stats::sd, na.rm = TRUE), n_boot = colSums(!is.na(boot)),
             row.names = NULL, stringsAsFactors = FALSE)
}

# CIs for every model x split x variant (+ paired messy - clean deltas).
dx_compare <- function(dx, cells, B = 500, seed = 685) {
  out <- list()
  for (i in seq_along(dx$splits)) {
    s <- dx$splits[i]
    cs <- cell_select(cells, split = s)
    if (!length(cs)) next
    message(sprintf("  dx bootstrap %s: %d cells, %d patients, B = %d", s, length(cs),
                    length(unique(unlist(lapply(cs, function(c) c$d$patient_id)))), B))
    bs <- dx_bootstrap_split(cs, B = B, seed = seed + 100 + i)
    bs$split <- s
    sizes <- purrr::map_dfr(cs, function(c) data.frame(
      model = c$model, data_variant = c$variant, n = nrow(c$d),
      n_patients = length(unique(c$d$patient_id)), n_in_scope = sum(!is.na(c$d$support_prob)),
      initial_correct_rate = mean(c$d$initial_correct[!is.na(c$d$support_prob)]),
      stringsAsFactors = FALSE))
    bs <- dplyr::left_join(bs, sizes, by = c("model", "data_variant"))
    out[[length(out) + 1]] <- bs
  }
  long <- dplyr::bind_rows(out)
  long$task <- dx$task
  long <- long[c("task", "model", "split", "data_variant", "metric", "estimate", "lo", "hi", "se",
                 "n_boot", "n", "n_patients", "n_in_scope", "initial_correct_rate")]
  list(long = long, table = dx_comparison_table(long, dx$models), B = B)
}

# One row per model x split x variant; numeric <metric>, <metric>_lo, <metric>_hi columns.
dx_comparison_table <- function(long, models) {
  l <- long[long$data_variant %in% DATA_VARIANTS, ]
  w <- tidyr::pivot_wider(
    l[c("task", "model", "split", "data_variant", "n", "n_patients", "n_in_scope",
        "initial_correct_rate", "metric", "estimate", "lo", "hi")],
    names_from = "metric", values_from = c("estimate", "lo", "hi"), names_glue = "{metric}_{.value}")
  names(w) <- sub("_estimate$", "", names(w))
  w <- as.data.frame(w)
  w <- w[order(match(w$data_variant, DATA_VARIANTS), match(w$split, SPLITS),
               match(w$model, model_levels(c(models, w$model)))), , drop = FALSE]
  rownames(w) <- NULL
  w
}

format_dx_comparison <- function(tab, which = c("all", "class", "agreement")) {
  which <- match.arg(which)
  ci <- function(m, digits = 3) if (m %in% names(tab))
    fmt_ci(tab[[m]], tab[[paste0(m, "_lo")]], tab[[paste0(m, "_hi")]], digits) else rep("", nrow(tab))
  base <- data.frame(Model = tab$model, Split = tab$split, Data = tab$data_variant,
                     `Events (patients)` = sprintf("%d (%d)", tab$n, tab$n_patients),
                     check.names = FALSE, stringsAsFactors = FALSE)
  cls <- data.frame(`Macro AUROC` = ci("macro_auroc"), `Macro AUPRC` = ci("macro_auprc"),
                    `Brier` = ci("brier_multiclass"), `Log loss` = ci("log_loss"),
                    `ECE` = ci("ece"), `Top-1` = ci("top1_acc"), `Top-3` = ci("top3_acc"),
                    check.names = FALSE, stringsAsFactors = FALSE)
  agr <- data.frame(`In scope` = as.character(tab$n_in_scope),
                    `Initial correct` = sprintf("%.3f", tab$initial_correct_rate),
                    `Agreement AUROC` = ci("agreement_auroc"),
                    `Alert rate when correct` = ci("alert_rate_when_correct"),
                    `Flag rate when incorrect` = ci("flag_rate_when_incorrect"),
                    `Precision (well supported)` = ci("precision_well_supported"),
                    check.names = FALSE, stringsAsFactors = FALSE)
  switch(which, all = cbind(base, cls, agr), class = cbind(base, cls), agreement = cbind(base, agr))
}

write_dx_comparison_markdown <- function(tab, path, B, thresholds = NULL) {
  lines <- c(
    "# dx_check: model comparison",
    "",
    sprintf("Point estimates with 95%% patient-level cluster-bootstrap percentile CIs (B = %d).", B),
    "Macro AUROC/AUPRC: unweighted mean of one-vs-rest values over classes. Brier: multiclass (sum over classes, range 0-2).",
    sprintf("ECE: top-label, %d equal-width bins. Top-k: true class among the k most probable classes.", ECE_BINS),
    "Agreement metrics use in-scope events only (proposed diagnosis is a modeled group) and the stored agreement_level.",
    ""
  )
  if (!is.null(thresholds)) {
    lines <- c(lines, "Agreement thresholds (decision_support.json):", "",
               knitr::kable(thresholds, format = "pipe", row.names = FALSE, digits = 3), "")
  }
  for (v in unique(tab$data_variant)) for (s in unique(tab$split[tab$data_variant == v])) {
    sub <- tab[tab$data_variant == v & tab$split == s, ]
    f <- format_dx_comparison(sub)
    f$Split <- NULL
    f$Data <- NULL
    lines <- c(lines, sprintf("## %s data, %s", v, s), "",
               knitr::kable(f, format = "pipe", row.names = FALSE), "")
  }
  writeLines(lines, path, useBytes = TRUE)
  invisible(path)
}

# Compare R point estimates with metrics.parquet (dx rows).
dx_crosscheck <- function(long, metrics, task = "dx_check") {
  if (is.null(metrics)) return(NULL)
  m <- metrics[metrics$task == task & metrics$metric %in% DX_METRICS, , drop = FALSE]
  if (!nrow(m)) return(NULL)
  if (!"data_variant" %in% names(m)) m$data_variant <- "clean"
  m$data_variant[is.na(m$data_variant)] <- "clean"
  if ("train_variant" %in% names(m)) {
    m <- m[is.na(m$train_variant) | m$train_variant == m$data_variant, , drop = FALSE]
  }
  j <- dplyr::inner_join(long[c("task", "model", "split", "data_variant", "metric", "estimate")],
                         m[c("task", "model", "split", "data_variant", "metric", "value")],
                         by = c("task", "model", "split", "data_variant", "metric"))
  names(j)[names(j) == "estimate"] <- "r_value"
  names(j)[names(j) == "value"] <- "python_value"
  j$abs_diff <- abs(j$r_value - j$python_value)
  j
}

plot_dx_forest <- function(long, models, variant = "clean",
                           splits = c("test_random", "test_temporal")) {
  d <- long[long$data_variant == variant & long$split %in% splits & long$metric %in% DX_METRICS, ]
  d$metric <- factor(DX_METRIC_LABELS[d$metric], levels = DX_METRIC_LABELS)
  d$model <- factor(d$model, levels = rev(model_levels(models)))
  d$split <- factor(d$split, levels = splits)
  ggplot2::ggplot(d, ggplot2::aes(x = .data$estimate, y = .data$model, colour = .data$model,
                                  shape = .data$split)) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = .data$lo, xmax = .data$hi), width = 0.3,
                           orientation = "y", position = ggplot2::position_dodge(width = 0.6)) +
    ggplot2::geom_point(size = 1.8, position = ggplot2::position_dodge(width = 0.6)) +
    ggplot2::facet_wrap(~metric, scales = "free_x", ncol = 4) +
    scale_color_model(models, guide = "none") +
    ggplot2::scale_shape_manual(values = c(test_random = 16, test_temporal = 17, oof = 15), name = "Split") +
    ggplot2::labs(x = "Estimate (95% patient-level bootstrap CI)", y = NULL,
                  title = sprintf("Diagnosis check: model comparison (%s data)", variant),
                  caption = "Lower is better for Brier, log loss, ECE and the alert rate when the initial diagnosis was correct.") +
    theme_ma685()
}

# ---- reliability of support_prob ------------------------------------------------------------------

dx_support_calibration <- function(cells) {
  purrr::map_dfr(cells, function(c) {
    ok <- !is.na(c$d$support_prob)
    y <- c$d$initial_correct[ok]
    p <- c$d$support_prob[ok]
    s <- calibration_stats(y, p)
    data.frame(model = c$model, split = c$split, data_variant = c$variant, n_in_scope = sum(ok),
               t(s), support_ece = ece_binary(p, y), check.names = FALSE, stringsAsFactors = FALSE)
  })
}

plot_dx_reliability <- function(cells, split = "test_random", variant = "clean", models,
                                thresholds = NULL, n_bins = 10) {
  cs <- cell_select(cells, split = split, variant = variant)
  if (!length(cs)) return(NULL)
  bins <- purrr::map_dfr(cs, function(c) {
    ok <- !is.na(c$d$support_prob)
    cbind(model = c$model, calibration_bins(c$d$initial_correct[ok], c$d$support_prob[ok], n_bins))
  })
  lo <- purrr::map_dfr(cs, function(c) {
    ok <- !is.na(c$d$support_prob)
    lc <- loess_curve(c$d$initial_correct[ok], c$d$support_prob[ok])
    if (nrow(lc)) cbind(model = c$model, lc) else NULL
  })
  lv <- model_levels(models)
  bins$model <- factor(bins$model, levels = lv)
  if (nrow(lo)) lo$model <- factor(lo$model, levels = lv)
  th <- NULL
  if (!is.null(thresholds)) {
    th <- tidyr::pivot_longer(thresholds[thresholds$model %in% bins$model, c("model", "well_supported", "uncertain")],
                              c("well_supported", "uncertain"), names_to = "cut", values_to = "x")
    th$model <- factor(th$model, levels = lv)
  }
  ggplot2::ggplot() +
    { if (!is.null(th)) ggplot2::geom_vline(data = th, ggplot2::aes(xintercept = .data$x),
                                            linetype = 3, colour = NEUTRAL_GREY) } +
    ggplot2::geom_abline(linetype = 2, colour = NEUTRAL_GREY) +
    { if (nrow(lo)) ggplot2::geom_line(data = lo, ggplot2::aes(.data$p, .data$obs, colour = .data$model),
                                       linewidth = 0.8) } +
    ggplot2::geom_pointrange(data = bins, ggplot2::aes(.data$mean_pred, .data$obs, ymin = .data$lo,
                                                       ymax = .data$hi, colour = .data$model),
                             size = 0.2, linewidth = 0.3) +
    ggplot2::facet_wrap(~model, nrow = 1) +
    ggplot2::coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    scale_color_model(models, guide = "none") +
    ggplot2::labs(x = "support_prob  (P(final = proposed | chart))",
                  y = "Observed share of correct initial diagnoses",
                  title = sprintf("Reliability of the support probability (%s data, %s)", variant, split),
                  caption = sprintf("In-scope events only. Points: %d quantile bins with Wilson 95%% CIs; line: loess; dashed: perfect calibration; dotted: agreement thresholds.", n_bins)) +
    theme_ma685()
}

# ---- agreement levels ---------------------------------------------------------------------------

dx_agreement_levels <- function(cells, min_cell = MIN_CELL) {
  out <- purrr::map_dfr(cells, function(c) {
    a <- agreement_table(c$d$support_prob, c$d$initial_correct, c$d$agreement_level, c$d$patient_id)
    cbind(model = c$model, split = c$split, data_variant = c$variant, a, stringsAsFactors = FALSE)
  })
  out$n_incorrect <- out$n - out$n_correct
  # n < 11 patients: the whole row is suppressed; fewer than 11 correct or incorrect events: the
  # correctness-derived values are suppressed.
  small_n <- out$n_patients < min_cell
  small_ev <- !small_n & (out$n_correct < min_cell | out$n_incorrect < min_cell)
  for (col in c("n", "n_patients", "n_correct", "n_incorrect", "correct_rate", "correct_lo",
                "correct_hi", "share")) out[[col]][small_n] <- NA
  for (col in c("n_correct", "n_incorrect", "correct_rate", "correct_lo", "correct_hi")) {
    out[[col]][small_ev] <- NA
  }
  out$suppression <- ifelse(small_n, paste0("n<", min_cell), ifelse(small_ev, paste0("events<", min_cell), "none"))
  out
}

plot_dx_agreement_levels <- function(al, split = "test_random", variant = "clean", models) {
  d <- al[al$split == split & al$data_variant == variant, ]
  if (!nrow(d)) return(NULL)
  d$level <- factor(d$level, levels = AGREEMENT_LEVELS, labels = AGREEMENT_LABELS[AGREEMENT_LEVELS])
  d$model <- factor(d$model, levels = model_levels(models))
  d$lab <- ifelse(is.na(d$share), "supp.", sprintf("%.0f%%", 100 * d$share))
  ggplot2::ggplot(d, ggplot2::aes(x = .data$level, y = .data$correct_rate, fill = .data$level)) +
    ggplot2::geom_col(width = 0.7, na.rm = TRUE) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = .data$correct_lo, ymax = .data$correct_hi), width = 0.2,
                           colour = NEUTRAL_DARK, na.rm = TRUE) +
    ggplot2::geom_text(ggplot2::aes(y = 0.03, label = .data$lab), vjust = 0, size = 3,
                       colour = NEUTRAL_DARK) +
    ggplot2::facet_wrap(~model, nrow = 1) +
    ggplot2::scale_fill_manual(values = agreement_palette(), guide = "none") +
    ggplot2::scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(round(100 * x), "%")) +
    ggplot2::labs(x = NULL, y = "Initial diagnosis confirmed (observed)",
                  title = sprintf("Observed correctness by agreement level (%s data, %s)", variant, split),
                  caption = paste("Bars: share of in-scope initial diagnoses that matched the confirmed final group, with Wilson 95% CIs.",
                                  "Number at the bottom of each bar: share of in-scope cases shown at that level.", sep = "\n")) +
    ggplot2::scale_x_discrete(labels = function(x) sub(" supported", "\nsupported", x)) +
    theme_ma685()
}

# ---- per-class, confusion, top-k ------------------------------------------------------------------

dx_per_class <- function(cells, min_cell = MIN_CELL) {
  out <- purrr::map_dfr(cells, function(c) {
    pc <- per_class_ovr(c$y, c$P)
    pc$n_pos_patients <- vapply(seq_len(ncol(c$P)), function(k)
      length(unique(c$d$patient_id[c$y == k])), numeric(1))
    cbind(model = c$model, split = c$split, data_variant = c$variant, pc, stringsAsFactors = FALSE)
  })
  small <- out$n_pos_patients < min_cell
  for (col in c("n_pos", "n_pos_patients", "auroc", "auprc", "prevalence")) out[[col]][small] <- NA
  out$suppressed <- small
  out
}

plot_dx_per_class <- function(pc, split = "test_random", variant = "clean", models, classes) {
  d <- pc[pc$split == split & pc$data_variant == variant, ]
  if (!nrow(d)) return(NULL)
  long <- tidyr::pivot_longer(d, c("auroc", "auprc"), names_to = "metric", values_to = "value")
  long$metric <- factor(c(auroc = "One-vs-rest AUROC", auprc = "One-vs-rest AUPRC")[long$metric],
                        levels = c("One-vs-rest AUROC", "One-vs-rest AUPRC"))
  long$class <- factor(long$class, levels = rev(classes))
  long$model <- factor(long$model, levels = model_levels(models))
  ref <- unique(d[!is.na(d$prevalence), c("class", "prevalence")])
  ref <- ref[!duplicated(ref$class), ]
  ref$metric <- factor("One-vs-rest AUPRC", levels = levels(long$metric))
  ref$class <- factor(ref$class, levels = rev(classes))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$value, y = .data$class, colour = .data$model)) +
    ggplot2::geom_point(data = ref, ggplot2::aes(x = .data$prevalence, y = .data$class),
                        inherit.aes = FALSE, shape = 124, size = 4, colour = NEUTRAL_GREY) +
    ggplot2::geom_point(position = ggplot2::position_dodge(width = 0.6), size = 1.8, na.rm = TRUE) +
    ggplot2::facet_wrap(~metric, scales = "free_x") +
    scale_color_model(models) +
    ggplot2::labs(x = NULL, y = "Confirmed final diagnosis group",
                  title = sprintf("Per-class discrimination (%s data, %s)", variant, split),
                  caption = sprintf("Grey ticks (AUPRC panel): class prevalence = no-skill AUPRC. Classes with < %d patients are suppressed.", MIN_CELL)) +
    theme_ma685()
}

dx_confusion <- function(c, classes, min_cell = MIN_CELL) {
  d <- confusion_long(c$d$true_class, c$d$pred_class, classes)
  d$model <- c$model
  d$split <- c$split
  d$data_variant <- c$variant
  small <- d$count > 0 & d$count < min_cell
  d$suppressed <- small
  d$count[small] <- NA
  d$row_prop[small] <- NA
  d$row_n[d$row_n < min_cell] <- NA
  d[c("model", "split", "data_variant", "true_class", "pred_class", "count", "row_n", "row_prop",
      "suppressed")]
}

plot_dx_confusion <- function(cm, classes) {
  cm$true_class <- factor(cm$true_class, levels = rev(classes))
  cm$pred_class <- factor(cm$pred_class, levels = classes)
  cm$lab <- ifelse(cm$suppressed, "<11", sprintf("%.2f", cm$row_prop))
  cm$dark <- !is.na(cm$row_prop) & cm$row_prop > 0.45
  ggplot2::ggplot(cm, ggplot2::aes(x = .data$pred_class, y = .data$true_class, fill = .data$row_prop)) +
    ggplot2::geom_tile(colour = "white", linewidth = 0.4) +
    ggplot2::geom_text(ggplot2::aes(label = .data$lab, colour = ifelse(.data$suppressed, "sup", ifelse(.data$dark, "dark", "light"))), size = 2.4) +
    ggplot2::scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, 1),
                                 na.value = "white", name = "Row share") +
    ggplot2::scale_colour_manual(values = c(dark = "white", light = NEUTRAL_DARK, sup = NEUTRAL_GREY), guide = "none") +
    ggplot2::labs(x = "Predicted class (arg-max)", y = "Confirmed final diagnosis group",
                  title = sprintf("Confusion matrix: %s (%s data, %s)", cm$model[1], cm$data_variant[1],
                                  cm$split[1]),
                  caption = sprintf("Row-normalized: each row sums to 1. Cells with 1-%d events are suppressed (<%d).",
                                    MIN_CELL - 1, MIN_CELL)) +
    theme_ma685() +
    ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 40, hjust = 1),
                   panel.grid = ggplot2::element_blank(), legend.position = "right")
}

dx_topk <- function(cells, k_max = 5) {
  purrr::map_dfr(cells, function(c) cbind(model = c$model, split = c$split, data_variant = c$variant,
                                         topk_curve(c$y, c$P, k_max), stringsAsFactors = FALSE))
}

plot_dx_topk <- function(tk, split = "test_random", models) {
  d <- tk[tk$split == split, ]
  if (!nrow(d)) return(NULL)
  d$model <- factor(d$model, levels = model_levels(models))
  d$data_variant <- factor(paste(d$data_variant, "data"), levels = paste(DATA_VARIANTS, "data"))
  ggplot2::ggplot(d, ggplot2::aes(.data$k, .data$accuracy, colour = .data$model)) +
    ggplot2::geom_line(linewidth = 0.7) +
    ggplot2::geom_point(size = 1.6) +
    ggplot2::facet_wrap(~data_variant) +
    ggplot2::scale_x_continuous(breaks = sort(unique(d$k))) +
    ggplot2::scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(round(100 * x), "%")) +
    scale_color_model(models) +
    ggplot2::labs(x = "k", y = "Top-k accuracy",
                  title = sprintf("Top-k accuracy (%s)", split),
                  caption = "Share of events whose confirmed final group is among the k most probable classes.") +
    theme_ma685()
}

# ---- subgroups ----------------------------------------------------------------------------------

DX_FAIRNESS_METRICS <- c("top1_acc", "top3_acc", "agreement_auroc", "alert_rate_when_correct",
                         "flag_rate_when_incorrect")

# Per model x attribute x level metrics on one split / data variant, with small-cell suppression:
# fewer than 11 patients -> the whole row; fewer than 11 patients with a correct (or an incorrect)
# in-scope initial diagnosis -> the agreement metrics and the initial-correct rate.
dx_subgroup_metrics <- function(cells, split = "test_random", variant = "clean",
                                attrs = SUBGROUP_ATTRS, min_cell = MIN_CELL) {
  cs <- cell_select(cells, split = split, variant = variant)
  out <- purrr::map_dfr(cs, function(c) {
    d <- c$d
    r <- true_class_rank(c$y, c$P)
    purrr::map_dfr(attrs, function(a) {
      purrr::map_dfr(sort(unique(d[[a]])), function(l) {
        i <- which(d[[a]] == l)
        ins <- i[!is.na(d$support_prob[i])]
        am <- agreement_metrics(d$support_prob[ins], d$initial_correct[ins], d$agreement_level[ins])
        data.frame(model = c$model, split = c$split, data_variant = c$variant, attribute = a, level = l,
                   n = length(i), n_patients = length(unique(d$patient_id[i])),
                   n_in_scope = length(ins),
                   n_correct_patients = length(unique(d$patient_id[ins][d$initial_correct[ins] == 1])),
                   n_incorrect_patients = length(unique(d$patient_id[ins][d$initial_correct[ins] == 0])),
                   initial_correct_rate = if (length(ins)) mean(d$initial_correct[ins]) else NA_real_,
                   top1_acc = mean(r[i] <= 1), top3_acc = mean(r[i] <= 3),
                   t(am[c("agreement_auroc", "alert_rate_when_correct", "flag_rate_when_incorrect")]),
                   stringsAsFactors = FALSE)
      })
    })
  })
  if (!nrow(out)) return(out)
  suppress_small_cells(
    out, min_cell = min_cell, n_col = "n_patients",
    count_cols = c("n", "n_patients", "n_in_scope", "n_correct_patients", "n_incorrect_patients"),
    outcome_cols = c("n_correct_patients", "n_incorrect_patients", "initial_correct_rate",
                     "agreement_auroc", "alert_rate_when_correct", "flag_rate_when_incorrect"),
    metric_cols = c("initial_correct_rate", DX_FAIRNESS_METRICS),
    pos_col = "n_correct_patients", neg_col = "n_incorrect_patients")
}

format_dx_fairness_table <- function(fm, min_cell = MIN_CELL) {
  f3 <- function(x) ifelse(is.na(x), "", sprintf("%.3f", x))
  data.frame(
    Model = fm$model, Attribute = fm$attribute, Level = fm$level,
    `n patients` = ifelse(fm$suppression == paste0("n<", min_cell), paste0("<", min_cell),
                          as.character(fm$n_patients)),
    `Top-1` = f3(fm$top1_acc), `Top-3` = f3(fm$top3_acc),
    `Initial correct` = ifelse(fm$suppressed, "suppressed", f3(fm$initial_correct_rate)),
    `Agreement AUROC` = f3(fm$agreement_auroc), `Alert rate when correct` = f3(fm$alert_rate_when_correct),
    `Flag rate when incorrect` = f3(fm$flag_rate_when_incorrect),
    check.names = FALSE, stringsAsFactors = FALSE
  )
}

plot_dx_fairness <- function(fm, models) {
  if (is.null(fm) || !nrow(fm)) return(NULL)
  lab <- DX_METRIC_LABELS[DX_FAIRNESS_METRICS]
  long <- tidyr::pivot_longer(fm, dplyr::all_of(DX_FAIRNESS_METRICS), names_to = "metric",
                              values_to = "value")
  long$level <- ifelse(long$suppressed, paste0(long$level, " (suppressed)"), long$level)
  long$metric <- factor(lab[long$metric], levels = lab)
  long$model <- factor(long$model, levels = model_levels(models))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$value, y = .data$level, colour = .data$model)) +
    ggplot2::geom_point(position = ggplot2::position_dodge(width = 0.6), size = 1.6, na.rm = TRUE) +
    ggplot2::facet_grid(attribute ~ metric, scales = "free", space = "free_y") +
    scale_color_model(models) +
    ggplot2::labs(x = NULL, y = NULL,
                  title = sprintf("Diagnosis check by subgroup (%s data, %s)", fm$data_variant[1], fm$split[1]),
                  caption = sprintf("Stored agreement levels. Subgroups with < %d patients are suppressed; agreement metrics are also suppressed when < %d patients had a correct (or an incorrect) initial diagnosis.",
                                    MIN_CELL, MIN_CELL)) +
    theme_ma685() +
    ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0))
}

# ---- clean vs messy -----------------------------------------------------------------------------

# clean_vs_messy.parquet -> one row per model x metric with the three grid cells and the deltas
# (relative to train clean / test clean).
dx_clean_vs_messy_table <- function(cvm, task = "dx_check", metrics = DX_METRICS) {
  if (is.null(cvm) || !nrow(cvm)) return(NULL)
  d <- cvm[cvm$task == task & cvm$metric %in% metrics, , drop = FALSE]
  if (!nrow(d)) return(NULL)
  d$grid <- paste(d$train_variant, d$test_variant, sep = "->")
  w <- tidyr::pivot_wider(d[c("model", "metric", "grid", "value")], names_from = "grid",
                          values_from = "value", values_fn = mean)
  for (g in DX_GRID_LEVELS) if (!g %in% names(w)) w[[g]] <- NA_real_
  w <- as.data.frame(w)
  w$delta_messy_messy <- w[["messy->messy"]] - w[["clean->clean"]]
  w$delta_clean_messy <- w[["clean->messy"]] - w[["clean->clean"]]
  w$lower_is_better <- w$metric %in% DX_LOWER_BETTER
  w <- w[order(match(w$metric, metrics), match(w$model, model_levels(w$model))),
         c("model", "metric", DX_GRID_LEVELS, "delta_messy_messy", "delta_clean_messy",
           "lower_is_better")]
  rownames(w) <- NULL
  w
}

plot_dx_clean_vs_messy <- function(cvm_tab, models,
                                   metrics = c("macro_auroc", "top1_acc", "top3_acc", "log_loss", "ece",
                                               "agreement_auroc", "alert_rate_when_correct",
                                               "flag_rate_when_incorrect")) {
  if (is.null(cvm_tab) || !nrow(cvm_tab)) return(NULL)
  d <- cvm_tab[cvm_tab$metric %in% metrics, ]
  long <- tidyr::pivot_longer(d, dplyr::all_of(DX_GRID_LEVELS), names_to = "grid", values_to = "value")
  long <- long[!is.na(long$value), ]
  long$grid <- factor(DX_GRID_LABELS[long$grid], levels = DX_GRID_LABELS)
  long$metric <- factor(DX_METRIC_LABELS[long$metric], levels = DX_METRIC_LABELS[metrics])
  long$model <- factor(long$model, levels = rev(model_levels(models)))
  rng <- dplyr::summarise(dplyr::group_by(long, .data$metric, .data$model),
                          lo = min(.data$value), hi = max(.data$value), .groups = "drop")
  ggplot2::ggplot(long, ggplot2::aes(x = .data$value, y = .data$model)) +
    ggplot2::geom_segment(data = rng, ggplot2::aes(x = .data$lo, xend = .data$hi, y = .data$model,
                                                   yend = .data$model), colour = NEUTRAL_LIGHT,
                          linewidth = 1.2) +
    ggplot2::geom_point(ggplot2::aes(colour = .data$grid, shape = .data$grid), size = 2.2) +
    ggplot2::facet_wrap(~metric, scales = "free_x", ncol = 4) +
    ggplot2::scale_colour_manual(values = grid_palette(), name = NULL) +
    ggplot2::scale_shape_manual(values = c(16, 17, 15), name = NULL) +
    ggplot2::labs(x = NULL, y = NULL, title = "Clean vs messy data (dx_check, from clean_vs_messy.parquet)",
                  caption = "Train variant -> test variant. Lower is better for log loss, ECE and the alert rate when the initial diagnosis was correct.") +
    theme_ma685()
}

# ---- normalization report -----------------------------------------------------------------------

# Every leaf of a JSON object as (path, value) rows; used as a lossless fallback table.
flatten_json <- function(x, prefix = NULL) {
  if (is.data.frame(x)) x <- as.list(x)
  if (is.list(x) && length(x)) {
    nm <- names(x)
    if (is.null(nm)) nm <- as.character(seq_along(x))
    return(dplyr::bind_rows(lapply(seq_along(x), function(i)
      flatten_json(x[[i]], paste(c(prefix, nm[i]), collapse = ".")))))
  }
  if (!length(x) || is.list(x)) return(NULL)
  data.frame(path = prefix %||% "", value = as.character(x), stringsAsFactors = FALSE)
}
`%||%` <- function(a, b) if (is.null(a)) b else a

# Structured summary of normalization_report.json. Layout handled (keys are matched loosely):
#   fields / per_field: {field: {n, auto, review, unmapped} or {auto_rate, review_rate, unmapped_rate}}
#   accuracy (or truth_accuracy, or top level): auto_precision, review_rate, unmapped_rate,
#     column_map_accuracy
#   unmapped_terms: [{field, term, count}]   date_ambiguity: {field: {count keys}}
dx_normalization_tables <- function(norm, min_cell = MIN_CELL) {
  if (is.null(norm)) return(NULL)
  num <- function(x) if (is.null(x) || !length(x)) NA_real_ else suppressWarnings(as.numeric(x[[1]]))
  as_rows <- function(x) {
    if (is.null(x)) return(NULL)
    if (is.data.frame(x)) return(x)
    if (is.list(x) && !is.null(names(x))) {
      return(dplyr::bind_rows(lapply(names(x), function(k) {
        v <- x[[k]]
        if (is.list(v)) data.frame(field = k, as.data.frame(lapply(v, function(e) if (is.list(e)) NA else e[1]),
                                                             stringsAsFactors = FALSE), stringsAsFactors = FALSE)
        else data.frame(field = k, value = v, stringsAsFactors = FALSE)
      })))
    }
    NULL
  }
  fields <- as_rows(norm$fields %||% norm$per_field %||% norm$mapping_rates)
  if (!is.null(fields) && nrow(fields)) {
    pick <- function(cands) {
      hit <- intersect(cands, names(fields))
      if (length(hit)) suppressWarnings(as.numeric(fields[[hit[1]]])) else rep(NA_real_, nrow(fields))
    }
    n <- pick(c("n", "n_values", "total", "count"))
    auto <- pick(c("auto_rate", "pct_auto", "auto_pct"))
    review <- pick(c("review_rate", "pct_review", "review_pct"))
    unmapped <- pick(c("unmapped_rate", "pct_unmapped", "unmapped_pct"))
    ac <- pick(c("auto", "n_auto"))
    rc <- pick(c("review", "n_review"))
    uc <- pick(c("unmapped", "n_unmapped"))
    if (all(is.na(n))) n <- ac + rc + uc
    auto <- ifelse(is.na(auto), ac / n, auto)
    review <- ifelse(is.na(review), rc / n, review)
    unmapped <- ifelse(is.na(unmapped), uc / n, unmapped)
    # percentages given as 0-100 -> rates
    scale100 <- function(v) if (any(v > 1, na.rm = TRUE)) v / 100 else v
    fields <- data.frame(field = fields$field, n = n, auto_rate = scale100(auto),
                         review_rate = scale100(review), unmapped_rate = scale100(unmapped),
                         auto_precision = pick(c("auto_precision")), stringsAsFactors = FALSE)
  }
  acc_src <- norm$accuracy %||% norm$truth_accuracy %||% norm$accuracy_vs_truth %||% norm
  acc_keys <- c("auto_precision", "review_rate", "unmapped_rate", "column_map_accuracy")
  accuracy <- data.frame(metric = acc_keys, value = vapply(acc_keys, function(k) num(acc_src[[k]]), numeric(1)),
                         stringsAsFactors = FALSE)
  accuracy <- accuracy[!is.na(accuracy$value), , drop = FALSE]
  terms <- norm$unmapped_terms
  if (!is.null(terms) && !is.data.frame(terms) && is.list(terms)) {
    terms <- if (!is.null(names(terms)) && all(vapply(terms, is.numeric, logical(1))))
      data.frame(term = names(terms), count = unlist(terms), stringsAsFactors = FALSE)
    else dplyr::bind_rows(lapply(terms, as.data.frame, stringsAsFactors = FALSE))
  }
  if (!is.null(terms) && nrow(terms) && "count" %in% names(terms)) {
    terms <- terms[order(-terms$count), , drop = FALSE]
    n_small <- sum(terms$count < min_cell)
    terms <- utils::head(terms[terms$count >= min_cell, , drop = FALSE], 25)
    attr(terms, "n_small") <- n_small
  }
  dates <- as_rows(norm$date_ambiguity)
  list(fields = fields, accuracy = accuracy, unmapped_terms = terms, dates = dates,
       flat = flatten_json(norm))
}

plot_dx_normalization <- function(fields) {
  if (is.null(fields) || !nrow(fields) || all(is.na(fields$auto_rate))) return(NULL)
  long <- tidyr::pivot_longer(fields[c("field", "auto_rate", "review_rate", "unmapped_rate")],
                              c("auto_rate", "review_rate", "unmapped_rate"), names_to = "status",
                              values_to = "rate")
  long$status <- factor(c(auto_rate = "auto-mapped", review_rate = "review", unmapped_rate = "unmapped")[long$status],
                        levels = c("unmapped", "review", "auto-mapped"))
  ord <- fields$field[order(fields$auto_rate)]
  long$field <- factor(long$field, levels = ord)
  ggplot2::ggplot(long, ggplot2::aes(x = .data$rate, y = .data$field, fill = .data$status)) +
    ggplot2::geom_col(width = 0.7, na.rm = TRUE) +
    ggplot2::scale_fill_manual(values = c(`auto-mapped` = AGREEMENT_COLORS[["well_supported"]],
                                          review = AGREEMENT_COLORS[["uncertain"]],
                                          unmapped = AGREEMENT_COLORS[["not_well_supported"]]),
                               name = NULL, breaks = c("auto-mapped", "review", "unmapped")) +
    ggplot2::scale_x_continuous(labels = function(x) paste0(round(100 * x), "%")) +
    ggplot2::labs(x = "Share of values", y = NULL,
                  title = "Normalization of the messy data (normalization_report.json)") +
    theme_ma685()
}

# Default model for the single-model figures (confusion matrix): decision_support.json `model` /
# `default_model`, then manifest `default_model` (string or {task: model}), else the model with the
# lowest log loss on clean oof (test_random if there is no oof).
dx_default_model <- function(dx, manifest, long = NULL) {
  cand <- c(dx$decision_support$model, dx$decision_support$default_model)
  dm <- manifest$default_model
  if (is.list(dm)) dm <- dm[[dx$task]]
  cand <- c(cand, dm)
  cand <- intersect(as.character(cand), dx$models)
  if (length(cand)) return(list(model = cand[1], how = "named in the run files"))
  if (!is.null(long)) {
    for (s in c("oof", "test_random")) {
      l <- long[long$metric == "log_loss" & long$split == s & long$data_variant == "clean", ]
      if (nrow(l)) return(list(model = l$model[which.min(l$estimate)],
                               how = sprintf("lowest log loss on clean %s", s)))
    }
  }
  list(model = dx$models[1], how = "first model")
}
