# compare_models.R -- bootstrap CIs, DeLong tests and the model-comparison table.

CI_METRICS <- c("auroc", "auprc", "brier", "sensitivity", "specificity")

# Patient-level (cluster) bootstrap.
# Resamples whole clusters (patients) with replacement so that repeat visits of the same patient
# stay together, recomputes `stat_fn(data_subset)` (a named numeric vector) B times and returns
# percentile CIs. The point estimate is stat_fn(data) on the original data.
cluster_bootstrap <- function(data, stat_fn, B = 500, cluster = "patient_id", conf = 0.95,
                              seed = NULL) {
  data <- as.data.frame(data)
  est <- stat_fn(data)
  rows_by_cluster <- split(seq_len(nrow(data)), data[[cluster]])
  k <- length(rows_by_cluster)
  if (!is.null(seed)) set.seed(seed)
  boot <- matrix(NA_real_, nrow = B, ncol = length(est), dimnames = list(NULL, names(est)))
  for (b in seq_len(B)) {
    idx <- unlist(rows_by_cluster[sample.int(k, k, replace = TRUE)], use.names = FALSE)
    boot[b, ] <- stat_fn(data[idx, , drop = FALSE])
  }
  alpha <- (1 - conf) / 2
  q <- function(x, pr) if (all(is.na(x))) NA_real_ else
    stats::quantile(x, pr, na.rm = TRUE, names = FALSE, type = 7)
  data.frame(
    stat = names(est),
    estimate = unname(est),
    lo = apply(boot, 2, q, pr = alpha),
    hi = apply(boot, 2, q, pr = 1 - alpha),
    se = apply(boot, 2, stats::sd, na.rm = TRUE),
    n_boot = colSums(!is.na(boot)),
    row.names = NULL, stringsAsFactors = FALSE
  )
}

# One row per index event, one probability column per model (only events every model scored).
wide_predictions <- function(preds, task, split, models) {
  d <- preds[preds$task == task & preds$split == split,
             c("patient_id", "encounter_id", "y_true", "model", "y_prob")]
  w <- tidyr::pivot_wider(d, names_from = "model", values_from = "y_prob")
  ms <- intersect(models, names(w))
  keep <- stats::complete.cases(w[ms])
  if (any(!keep)) {
    warning(sprintf("%s/%s: %d index events are not scored by every model and were dropped from the paired comparison.",
                    task, split, sum(!keep)), call. = FALSE)
  }
  as.data.frame(w[keep, c("patient_id", "encounter_id", "y_true", ms)])
}

# DeLong test of AUROC for each model vs the baseline on the same events (paired).
# NOTE: DeLong's variance assumes independent observations. Repeat index events of the same
# patient are clustered, so these p-values are somewhat anti-conservative. The patient-level
# bootstrap CI of the AUROC difference (delta_auroc_vs_logreg) respects the clustering.
delong_vs_baseline <- function(wide, models, baseline = "logreg") {
  if (!baseline %in% models) return(NULL)
  roc_of <- function(m) pROC::roc(wide$y_true, wide[[m]], levels = c(0, 1), direction = "<",
                                  quiet = TRUE)
  r0 <- roc_of(baseline)
  purrr::map_dfr(setdiff(models, baseline), function(m) {
    r1 <- roc_of(m)
    tt <- pROC::roc.test(r1, r0, method = "delong", paired = TRUE)
    data.frame(model = m, baseline = baseline,
               auroc_model = as.numeric(pROC::auc(r1)), auroc_baseline = as.numeric(pROC::auc(r0)),
               delong_z = unname(tt$statistic), delong_p = tt$p.value, stringsAsFactors = FALSE)
  })
}

# Bootstrap every model on one task x split with the SAME patient resamples (paired), so the
# CI of the AUROC difference vs logreg is valid too.
bootstrap_task_split <- function(wide, models, thresholds, B, seed, baseline = "logreg") {
  stat_fn <- function(w) {
    out <- numeric(0)
    for (m in models) {
      v <- core_metrics(w$y_true, w[[m]], thresholds[[m]])
      names(v) <- paste(m, names(v), sep = "|")
      out <- c(out, v)
    }
    if (baseline %in% models) {
      for (m in setdiff(models, baseline)) {
        out[paste(m, "delta_auroc_vs_logreg", sep = "|")] <-
          out[[paste(m, "auroc", sep = "|")]] - out[[paste(baseline, "auroc", sep = "|")]]
      }
    }
    out
  }
  bs <- cluster_bootstrap(wide, stat_fn, B = B, seed = seed)
  parts <- strsplit(bs$stat, "|", fixed = TRUE)
  bs$model <- vapply(parts, `[`, "", 1)
  bs$metric <- vapply(parts, `[`, "", 2)
  bs$stat <- NULL
  bs
}

# Main entry: CIs for every task x model x split, DeLong on test_random.
compare_models <- function(run, B = 500, seed = 685, delong_split = "test_random") {
  preds <- run$predictions
  out <- list()
  delong <- list()
  i <- 0
  for (task in run$tasks) {
    for (split in intersect(SPLITS, unique(preds$split[preds$task == task]))) {
      i <- i + 1
      models <- intersect(run$models, unique(preds$model[preds$task == task & preds$split == split]))
      wide <- wide_predictions(preds, task, split, models)
      thr <- run$thresholds[run$thresholds$task == task, ]
      thr <- stats::setNames(as.list(thr$threshold), thr$model)
      message(sprintf("  bootstrap %s / %s: %d events, %d patients, B = %d",
                      task, split, nrow(wide), length(unique(wide$patient_id)), B))
      bs <- bootstrap_task_split(wide, models, thr, B = B, seed = seed + i)
      bs$task <- task
      bs$split <- split
      bs$n <- nrow(wide)
      bs$n_patients <- length(unique(wide$patient_id))
      bs$prevalence <- mean(wide$y_true)
      bs$threshold <- unlist(thr[bs$model])
      out[[length(out) + 1]] <- bs
      if (split == delong_split) {
        dl <- delong_vs_baseline(wide, models)
        if (!is.null(dl) && nrow(dl)) {
          dl$task <- task
          dl$split <- split
          delong[[length(delong) + 1]] <- dl
        }
      }
    }
  }
  long <- dplyr::bind_rows(out)
  long <- long[c("task", "model", "split", "metric", "estimate", "lo", "hi", "se", "n_boot",
                 "n", "n_patients", "prevalence", "threshold")]
  delong <- dplyr::bind_rows(delong)
  list(long = long, delong = delong, table = comparison_table(long, delong, run$models), B = B)
}

# One row per task x model x split with numeric estimate/lo/hi columns.
comparison_table <- function(long, delong, models = MODEL_LEVELS) {
  w <- tidyr::pivot_wider(
    long[c("task", "model", "split", "n", "n_patients", "prevalence", "threshold",
           "metric", "estimate", "lo", "hi")],
    names_from = "metric", values_from = c("estimate", "lo", "hi"), names_glue = "{metric}_{.value}"
  )
  names(w) <- sub("_estimate$", "", names(w))
  if (nrow(delong)) {
    w <- dplyr::left_join(w, delong[c("task", "split", "model", "delong_z", "delong_p")],
                          by = c("task", "split", "model"))
  } else {
    w$delong_z <- NA_real_
    w$delong_p <- NA_real_
  }
  w$model <- factor(w$model, levels = model_levels(c(models, w$model)))
  w$split <- factor(w$split, levels = SPLITS)
  w <- dplyr::arrange(w, .data$task, .data$split, .data$model)
  w$model <- as.character(w$model)
  w$split <- as.character(w$split)
  as.data.frame(w)
}

fmt_ci <- function(est, lo, hi, digits = 3) {
  f <- paste0("%.", digits, "f")
  ifelse(is.na(est), "",
         ifelse(is.na(lo), sprintf(f, est),
                sprintf(paste0(f, " (", f, ", ", f, ")"), est, lo, hi)))
}
fmt_p <- function(p) ifelse(is.na(p), "", ifelse(p < 0.001, "<0.001", sprintf("%.3f", p)))

# Human-readable version of the comparison table.
format_comparison_table <- function(tab) {
  data.frame(
    Model = tab$model, Split = tab$split, `Events (patients)` = sprintf("%d (%d)", tab$n, tab$n_patients),
    Prevalence = sprintf("%.3f", tab$prevalence), Threshold = sprintf("%.3f", tab$threshold),
    AUROC = fmt_ci(tab$auroc, tab$auroc_lo, tab$auroc_hi),
    AUPRC = fmt_ci(tab$auprc, tab$auprc_lo, tab$auprc_hi),
    Brier = fmt_ci(tab$brier, tab$brier_lo, tab$brier_hi),
    Sensitivity = fmt_ci(tab$sensitivity, tab$sensitivity_lo, tab$sensitivity_hi),
    Specificity = fmt_ci(tab$specificity, tab$specificity_lo, tab$specificity_hi),
    `dAUROC vs logreg` = if ("delta_auroc_vs_logreg" %in% names(tab))
      fmt_ci(tab$delta_auroc_vs_logreg, tab$delta_auroc_vs_logreg_lo, tab$delta_auroc_vs_logreg_hi)
      else "",
    `DeLong p` = fmt_p(tab$delong_p),
    check.names = FALSE, stringsAsFactors = FALSE
  )
}

write_comparison_markdown <- function(tab, path, B) {
  lines <- c(
    "# Model comparison",
    "",
    sprintf("Point estimates with 95%% patient-level cluster-bootstrap percentile CIs (B = %d).", B),
    "Sensitivity/specificity use the stored threshold (positive if y_prob >= threshold).",
    "dAUROC = AUROC(model) - AUROC(logreg), paired bootstrap on the same patient resamples.",
    "DeLong p (test_random only) compares each model's AUROC with logreg; it ignores the clustering of repeat visits within patients, so it is somewhat anti-conservative.",
    ""
  )
  for (task in unique(tab$task)) {
    sub <- tab[tab$task == task, ]
    lines <- c(lines, paste0("## ", task), "",
               knitr::kable(format_comparison_table(sub), format = "pipe", row.names = FALSE), "")
  }
  writeLines(lines, path, useBytes = TRUE)
  invisible(path)
}

# Compare R's point estimates with the Python metrics.parquet values.
crosscheck_python_metrics <- function(long, metrics) {
  if (is.null(metrics)) return(NULL)
  py <- metrics[metrics$metric %in% CI_METRICS, c("task", "model", "split", "metric", "value")]
  j <- dplyr::inner_join(long[c("task", "model", "split", "metric", "estimate")], py,
                         by = c("task", "model", "split", "metric"))
  j$abs_diff <- abs(j$estimate - j$value)
  names(j)[names(j) == "value"] <- "python_value"
  names(j)[names(j) == "estimate"] <- "r_value"
  j
}

# ROC and PR curve data for all models on a split.
curve_data <- function(preds, split) {
  d <- preds[preds$split == split, ]
  grp <- split(d, list(d$task, d$model), drop = TRUE)
  roc <- purrr::map_dfr(grp, function(g) {
    cbind(task = g$task[1], model = g$model[1], roc_points(g$y_true, g$y_prob))
  })
  pr <- purrr::map_dfr(grp, function(g) {
    cbind(task = g$task[1], model = g$model[1], prevalence = mean(g$y_true),
          pr_points(g$y_true, g$y_prob))
  })
  list(roc = roc, pr = pr)
}

plot_roc_pr <- function(preds, split, models) {
  cd <- curve_data(preds, split)
  cd$roc$model <- factor(cd$roc$model, levels = model_levels(models))
  cd$pr$model <- factor(cd$pr$model, levels = model_levels(models))
  cd$roc$task <- task_factor(cd$roc$task)
  cd$pr$task <- task_factor(cd$pr$task)
  prev <- unique(cd$pr[c("task", "prevalence")])
  p_roc <- ggplot2::ggplot(cd$roc, ggplot2::aes(.data$fpr, .data$tpr, colour = .data$model)) +
    ggplot2::geom_abline(linetype = 2, colour = NEUTRAL_GREY) +
    ggplot2::geom_step(linewidth = 0.6, direction = "vh") +
    ggplot2::facet_wrap(~task) +
    ggplot2::coord_equal() +
    scale_color_model(models) +
    ggplot2::labs(x = "1 - specificity (FPR)", y = "Sensitivity (TPR)", title = "ROC") +
    theme_ma685()
  p_pr <- ggplot2::ggplot(cd$pr, ggplot2::aes(.data$recall, .data$precision, colour = .data$model)) +
    ggplot2::geom_hline(data = prev, ggplot2::aes(yintercept = .data$prevalence), linetype = 2,
                        colour = NEUTRAL_GREY) +
    ggplot2::geom_step(linewidth = 0.6, direction = "vh") +
    ggplot2::facet_wrap(~task) +
    ggplot2::coord_cartesian(xlim = c(0, 1), ylim = c(0, 1)) +
    scale_color_model(models) +
    ggplot2::labs(x = "Recall (sensitivity)", y = "Precision (PPV)", title = "Precision-recall",
                  caption = "Dashed line: prevalence (no-skill precision).") +
    theme_ma685()
  patchwork::wrap_plots(p_roc, p_pr, ncol = 1, guides = "collect") +
    patchwork::plot_annotation(title = paste("Discrimination on", split),
                               theme = theme_ma685()) &
    ggplot2::theme(legend.position = "bottom")
}

# Forest plot of bootstrap CIs for one metric across models and splits.
plot_metric_forest <- function(long, metric = "auroc", models) {
  d <- long[long$metric == metric, ]
  d$model <- factor(d$model, levels = rev(model_levels(models)))
  d$split <- factor(d$split, levels = SPLITS)
  d$task <- task_factor(d$task)
  ggplot2::ggplot(d, ggplot2::aes(x = .data$estimate, y = .data$model, colour = .data$model)) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = .data$lo, xmax = .data$hi), width = 0.25,
                           orientation = "y") +
    ggplot2::geom_point(size = 2) +
    ggplot2::facet_grid(split ~ task, scales = "free_x") +
    scale_color_model(models, guide = "none") +
    ggplot2::labs(x = paste0(toupper(metric), " (95% patient-level bootstrap CI)"), y = NULL,
                  title = paste(toupper(metric), "by model, task and split")) +
    theme_ma685()
}
