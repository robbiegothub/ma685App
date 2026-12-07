# decision_curves.R -- decision curve analysis (net benefit) with dcurves.

# Threshold range: from 1% up to a task-specific maximum (2.5x prevalence, at least 0.3, at most 0.8),
# which covers clinically plausible thresholds without drowning the plot in negative net benefit.
dca_thresholds <- function(prevalence, step = 0.01) {
  upper <- min(0.8, max(0.3, round(2.5 * prevalence, 2)))
  seq(step, upper, by = step)
}

# Net benefit for every model plus "treat all" / "treat none" on one split.
decision_curve_data <- function(preds, split, models) {
  d <- preds[preds$split == split, ]
  purrr::map_dfr(unique(d$task), function(task) {
    ms <- intersect(models, unique(d$model[d$task == task]))
    wide <- wide_predictions(d, task, split, ms)
    f <- stats::as.formula(paste("y_true ~", paste(sprintf("`%s`", ms), collapse = " + ")))
    res <- suppressMessages(dcurves::dca(f, data = wide, thresholds = dca_thresholds(mean(wide$y_true))))
    tb <- dplyr::as_tibble(res)
    tb$label <- as.character(tb$label)
    tb$task <- task
    tb$split <- split
    tb$prevalence <- mean(wide$y_true)
    as.data.frame(tb[c("task", "split", "variable", "label", "threshold", "net_benefit",
                       "prevalence", "n")])
  })
}

plot_decision_curves <- function(dc, models) {
  ref_cols <- c("Treat all" = NEUTRAL_GREY, "Treat none" = NEUTRAL_DARK)
  dc$curve <- ifelse(dc$variable == "all", "Treat all",
                     ifelse(dc$variable == "none", "Treat none", dc$variable))
  lv <- c(model_levels(intersect(dc$curve, c(models, unique(dc$variable)))), names(ref_cols))
  dc$curve <- factor(dc$curve, levels = lv)
  dc$is_ref <- dc$variable %in% c("all", "none")
  # keep the y axis readable: clip far-negative "treat all" values
  dc$net_benefit_plot <- ifelse(dc$net_benefit < -0.25 * dc$prevalence, NA, dc$net_benefit)
  dc$task <- task_factor(dc$task)
  cols <- c(model_palette(setdiff(lv, names(ref_cols))), ref_cols)
  ggplot2::ggplot(dc, ggplot2::aes(.data$threshold, .data$net_benefit_plot, colour = .data$curve,
                                   linetype = .data$is_ref)) +
    ggplot2::geom_line(linewidth = 0.7, na.rm = TRUE) +
    ggplot2::facet_wrap(~task, scales = "free") +
    ggplot2::scale_colour_manual(values = cols, name = NULL) +
    ggplot2::scale_linetype_manual(values = c(`FALSE` = "solid", `TRUE` = "dashed"), guide = "none") +
    ggplot2::scale_x_continuous(labels = function(x) paste0(round(100 * x), "%")) +
    ggplot2::labs(x = "Threshold probability", y = "Net benefit",
                  title = paste("Decision curves on", unique(dc$split)[1]),
                  caption = "Net benefit = TP/n - FP/n x pt/(1 - pt). Very negative 'treat all' values are clipped.") +
    theme_ma685()
}
