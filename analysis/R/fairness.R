# fairness.R -- subgroup performance and calibration, with small-cell suppression.

MIN_CELL <- 11  # DATA_HANDLING.md rule 4: suppress any cell with fewer than 11 patients.

FAIRNESS_METRICS <- c("prevalence", "auroc", "oe_ratio", "sensitivity", "fnr", "specificity", "fpr",
                      "mean_pred")

# Per task x model x attribute x level metrics on one split.
#   n            index events in the subgroup
#   n_patients   distinct patients in the subgroup
#   n_pos_patients / n_neg_patients  distinct patients with >= 1 positive / negative index event
#   oe_ratio     calibration-in-the-large as observed / expected events (sum(y) / sum(p))
#   sensitivity, fnr, specificity, fpr  at the stored threshold (y_prob >= threshold is positive)
subgroup_metrics <- function(preds, thresholds, split = "test_random", attrs = SUBGROUP_ATTRS,
                             min_cell = MIN_CELL) {
  d <- preds[preds$split == split, c("task", "model", "patient_id", "y_true", "y_prob", attrs)]
  d <- dplyr::left_join(d, thresholds[c("task", "model", "threshold")], by = c("task", "model"))
  long <- tidyr::pivot_longer(d, dplyr::all_of(attrs), names_to = "attribute", values_to = "level")
  out <- dplyr::summarise(
    dplyr::group_by(long, .data$task, .data$model, .data$attribute, .data$level),
    n = dplyr::n(),
    n_patients = dplyr::n_distinct(.data$patient_id),
    n_pos_patients = dplyr::n_distinct(.data$patient_id[.data$y_true == 1]),
    n_neg_patients = dplyr::n_distinct(.data$patient_id[.data$y_true == 0]),
    n_events = sum(.data$y_true),
    prevalence = mean(.data$y_true),
    auroc = auroc_fast(.data$y_true, .data$y_prob),
    oe_ratio = sum(.data$y_true) / sum(.data$y_prob),
    sensitivity = threshold_metrics(.data$y_true, .data$y_prob, .data$threshold[1])[["sensitivity"]],
    specificity = threshold_metrics(.data$y_true, .data$y_prob, .data$threshold[1])[["specificity"]],
    mean_pred = mean(.data$y_prob),
    threshold = .data$threshold[1],
    .groups = "drop"
  )
  out$fnr <- 1 - out$sensitivity
  out$fpr <- 1 - out$specificity
  out$split <- split
  out <- out[c("task", "model", "split", "attribute", "level", "n", "n_patients", "n_pos_patients",
               "n_neg_patients", "n_events", FAIRNESS_METRICS, "threshold")]
  out <- out[order(out$task, match(out$model, model_levels(out$model)), out$attribute, out$level), ]
  suppress_small_cells(as.data.frame(out), min_cell = min_cell)
}

# Small-cell suppression.
#  * Rows whose subgroup has fewer than `min_cell` distinct patients are fully suppressed: every
#    count and metric becomes NA and `suppression` = "n<11".
#  * Rows where fewer than `min_cell` patients have (or lack) the outcome keep n / n_patients but
#    lose everything derived from the outcome (event counts, prevalence, AUROC, O/E, sensitivity,
#    FNR, specificity, FPR), with `suppression` = "events<11". Otherwise the small event count
#    could be recovered from prevalence x n.
suppress_small_cells <- function(df, min_cell = MIN_CELL, n_col = "n_patients",
                                 count_cols = c("n", "n_patients", "n_pos_patients",
                                                "n_neg_patients", "n_events"),
                                 outcome_cols = c("n_pos_patients", "n_neg_patients", "n_events",
                                                  "prevalence", "auroc", "oe_ratio", "sensitivity",
                                                  "fnr", "specificity", "fpr"),
                                 metric_cols = FAIRNESS_METRICS,
                                 pos_col = "n_pos_patients", neg_col = "n_neg_patients") {
  count_cols <- intersect(count_cols, names(df))
  outcome_cols <- intersect(outcome_cols, names(df))
  metric_cols <- intersect(metric_cols, names(df))
  small_n <- !is.na(df[[n_col]]) & df[[n_col]] < min_cell
  small_events <- rep(FALSE, nrow(df))
  if (all(c(pos_col, neg_col) %in% names(df))) {
    small_events <- !small_n & (df[[pos_col]] < min_cell | df[[neg_col]] < min_cell)
  }
  for (col in union(count_cols, metric_cols)) df[[col]][small_n] <- NA
  for (col in outcome_cols) df[[col]][small_events] <- NA
  df$suppressed <- small_n | small_events
  df$suppression <- ifelse(small_n, paste0("n<", min_cell),
                           ifelse(small_events, paste0("events<", min_cell), "none"))
  df
}

# Display version: suppressed counts show as "<11".
format_fairness_table <- function(fm, min_cell = MIN_CELL) {
  f3 <- function(x) ifelse(is.na(x), "", sprintf("%.3f", x))
  data.frame(
    Model = fm$model, Attribute = fm$attribute, Level = fm$level,
    `n patients` = ifelse(fm$suppression == paste0("n<", min_cell), paste0("<", min_cell),
                          as.character(fm$n_patients)),
    Prevalence = ifelse(fm$suppressed, "suppressed", f3(fm$prevalence)),
    AUROC = f3(fm$auroc), `O/E` = f3(fm$oe_ratio),
    Sensitivity = f3(fm$sensitivity), FNR = f3(fm$fnr),
    Specificity = f3(fm$specificity), FPR = f3(fm$fpr),
    check.names = FALSE, stringsAsFactors = FALSE
  )
}

plot_fairness <- function(fm, task, models) {
  d <- fm[fm$task == task, ]
  lab <- c(auroc = "AUROC", oe_ratio = "O/E ratio", fnr = "FNR (1 - sens.)", fpr = "FPR (1 - spec.)")
  long <- tidyr::pivot_longer(d, dplyr::all_of(names(lab)), names_to = "metric", values_to = "value")
  long$level <- ifelse(long$suppressed, paste0(long$level, " (suppressed)"), long$level)
  long$metric <- factor(lab[long$metric], levels = lab)
  long$model <- factor(long$model, levels = model_levels(models))
  ref <- data.frame(metric = factor(lab["oe_ratio"], levels = lab), x = 1)
  ggplot2::ggplot(long, ggplot2::aes(x = .data$value, y = .data$level, colour = .data$model)) +
    ggplot2::geom_vline(data = ref, ggplot2::aes(xintercept = .data$x), linetype = 2,
                        colour = NEUTRAL_GREY) +
    ggplot2::geom_point(position = ggplot2::position_dodge(width = 0.6), size = 1.6, na.rm = TRUE) +
    ggplot2::facet_grid(attribute ~ metric, scales = "free", space = "free_y") +
    scale_color_model(models) +
    ggplot2::labs(x = NULL, y = NULL,
                  title = paste("Subgroup performance:", task_label(task)),
                  caption = sprintf("Split: %s. Thresholds as stored in thresholds.json. Subgroups with < %d patients (or < %d patients with/without the outcome) are suppressed.",
                                    unique(d$split)[1], MIN_CELL, MIN_CELL)) +
    theme_ma685() +
    ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0))
}

# Calibration by subgroup level for one task x attribute: quintile points + loess lines,
# one panel per model. Suppressed levels are left out.
plot_subgroup_calibration <- function(preds, fm, task, attribute, split = "test_random", models,
                                      n_bins = 5, min_loess_n = 300) {
  ok <- fm[fm$task == task & fm$attribute == attribute & !fm$suppressed, ]
  keep_levels <- unique(ok$level)
  d <- preds[preds$task == task & preds$split == split & preds[[attribute]] %in% keep_levels, ]
  if (!nrow(d)) return(NULL)
  d$level <- d[[attribute]]
  grp <- split(d, list(d$model, d$level), drop = TRUE)
  bins <- purrr::map_dfr(grp, function(g) cbind(model = g$model[1], level = g$level[1],
                                                calibration_bins(g$y_true, g$y_prob, n_bins)))
  lo <- purrr::map_dfr(grp, function(g) {
    if (nrow(g) < min_loess_n) return(NULL)
    # wider span and 5-95% range: subgroups are small, so keep the smoother stable
    lc <- loess_curve(g$y_true, g$y_prob, span = 1, probs = c(0.05, 0.95))
    if (nrow(lc)) cbind(model = g$model[1], level = g$level[1], lc) else NULL
  })
  lim <- min(1, 1.05 * max(c(bins$obs, bins$mean_pred, if (nrow(lo)) c(lo$p, lo$obs))))
  lv <- sort(keep_levels)
  if (attribute == "age_band") lv <- intersect(AGE_BANDS, keep_levels)
  cols <- stats::setNames(wes_discrete(length(lv)), lv)
  bins$model <- factor(bins$model, levels = model_levels(models))
  if (nrow(lo)) lo$model <- factor(lo$model, levels = model_levels(models))
  dropped <- setdiff(unique(fm$level[fm$task == task & fm$attribute == attribute]), keep_levels)
  ggplot2::ggplot() +
    ggplot2::geom_abline(linetype = 2, colour = NEUTRAL_GREY) +
    { if (nrow(lo)) ggplot2::geom_line(data = lo, ggplot2::aes(.data$p, .data$obs, colour = .data$level),
                                        linewidth = 0.7) } +
    ggplot2::geom_point(data = bins, ggplot2::aes(.data$mean_pred, .data$obs, colour = .data$level),
                        size = 1.4) +
    ggplot2::facet_wrap(~model, nrow = 1) +
    ggplot2::coord_equal(xlim = c(0, lim), ylim = c(0, lim)) +
    ggplot2::scale_colour_manual(values = cols, name = attribute) +
    ggplot2::labs(x = "Predicted risk", y = "Observed risk",
                  title = sprintf("Calibration by %s: %s (%s)", attribute, task_label(task), split),
                  caption = paste0(sprintf("Points: %d quantile bins per subgroup; lines: loess (subgroups with >= %d index events, span 1). ",
                                           n_bins, min_loess_n),
                                   if (length(dropped)) paste0("Suppressed (small cells): ",
                                                               paste(dropped, collapse = ", "), ".")
                                   else "")) +
    theme_ma685()
}
