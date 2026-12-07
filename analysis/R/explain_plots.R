# explain_plots.R -- global importance bars, SHAP-style beeswarms and PDP lines (from Python
# outputs; nothing is recomputed here).
#
# Importance methods (docs/run_outputs.md) are on different scales, so values are never compared
# across methods. Only `permutation` (AUROC drop on test_random, same units for every model) is
# drawn with models side by side; every other method gets its own panel per model, because e.g.
# `mean_abs_contribution` is on the probability scale for rf and log-odds for the others.

METHOD_LABELS <- c(
  coef = "Standardized coefficient (signed)",
  impurity = "Impurity decrease",
  gain = "Gain (normalized)",
  ebm_term = "EBM mean |term score|",
  permutation = "Permutation (AUROC drop, test_random)",
  mean_abs_contribution = "Mean |local contribution|"
)
CROSS_MODEL_METHODS <- c("permutation")

method_label <- function(x) ifelse(x %in% names(METHOD_LABELS), METHOD_LABELS[x], x)

# Label helper for "ordered within facet" bar charts.
within_label <- function(x) sub("___.*$", "", x)

top_features <- function(d, by, top_n) {
  top <- dplyr::summarise(dplyr::group_by(d, dplyr::across(dplyr::all_of(by)), .data$feature),
                          score = max(abs(.data$importance), na.rm = TRUE), .groups = "drop")
  top <- dplyr::slice_max(dplyr::group_by(top, dplyr::across(dplyr::all_of(by))), .data$score,
                          n = top_n, with_ties = FALSE)
  dplyr::inner_join(d, dplyr::ungroup(top), by = c(by, "feature"))
}

# Permutation importance: the one method comparable across models (same units).
plot_importance_permutation <- function(gi, task, models, top_n = 12) {
  d <- gi[gi$task == task & gi$method %in% CROSS_MODEL_METHODS, ]
  if (!nrow(d)) return(NULL)
  d <- top_features(d, "method", top_n)
  d$feature <- factor(d$feature, levels = unique(d$feature[order(d$score)]))
  d$model <- factor(d$model, levels = model_levels(models))
  dodge <- ggplot2::position_dodge(width = 0.8, preserve = "single")
  ggplot2::ggplot(d, ggplot2::aes(x = .data$importance, y = .data$feature, fill = .data$model)) +
    ggplot2::geom_col(position = dodge, width = 0.75) +
    ggplot2::geom_errorbar(data = d[!is.na(d$importance_sd), ],
                           ggplot2::aes(xmin = .data$importance - .data$importance_sd,
                                        xmax = .data$importance + .data$importance_sd,
                                        group = .data$model),
                           position = dodge, width = 0.3, colour = NEUTRAL_DARK, linewidth = 0.3,
                           orientation = "y") +
    ggplot2::geom_vline(xintercept = 0, colour = NEUTRAL_GREY) +
    scale_fill_model(models) +
    ggplot2::labs(x = "AUROC drop when the feature is permuted (test_random)", y = NULL,
                  title = paste("Permutation importance:", task_label(task)),
                  caption = sprintf("Top %d raw input features (largest drop over models). Error bars: +/- 1 SD over permutation repeats.", top_n)) +
    theme_ma685()
}

# Every other method: one panel per method x model, each on its own scale.
plot_importance_by_model <- function(gi, task, models, top_n = 10) {
  d <- gi[gi$task == task & !gi$method %in% CROSS_MODEL_METHODS, ]
  if (!nrow(d)) return(NULL)
  d <- top_features(d, c("method", "model"), top_n)
  d$model <- factor(d$model, levels = model_levels(models))
  d$panel <- paste0(d$model, ": ", method_label(d$method))
  d$panel <- factor(d$panel, levels = unique(d$panel[order(d$model, d$method)]))
  d$key <- paste(d$feature, d$panel, sep = "___")
  d$key <- factor(d$key, levels = unique(d$key[order(d$panel, abs(d$importance))]))
  scale_note <- if ("mean_abs_contribution" %in% d$method)
    " Mean |local contribution| is on the probability scale for rf and log-odds for the other models." else ""
  ggplot2::ggplot(d, ggplot2::aes(x = .data$importance, y = .data$key, fill = .data$model)) +
    ggplot2::geom_col(width = 0.7) +
    ggplot2::geom_vline(xintercept = 0, colour = NEUTRAL_GREY) +
    ggplot2::facet_wrap(~panel, scales = "free", ncol = 2) +
    ggplot2::scale_y_discrete(labels = within_label) +
    scale_fill_model(models, guide = "none") +
    ggplot2::labs(x = "Importance (units differ by panel; compare only within a panel)", y = NULL,
                  title = paste("Model-specific feature importance:", task_label(task)),
                  caption = paste0(sprintf("Top %d features per model and method.", top_n),
                                   scale_note)) +
    theme_ma685()
}

# Deterministic quasi-beeswarm offsets: points with similar x are spread vertically.
beeswarm_offset <- function(x, n_bins = 60, width = 0.4) {
  if (!length(x)) return(numeric(0))
  b <- if (length(unique(x)) > 1) cut(x, breaks = n_bins, labels = FALSE) else rep(1L, length(x))
  ord <- stats::ave(seq_along(x), b, FUN = seq_along)
  cnt <- stats::ave(seq_along(x), b, FUN = length)
  off <- ceiling((ord - 1) / 2) * ifelse(ord %% 2 == 0, 1, -1)
  off * width / max(1, ceiling((max(cnt) - 1) / 2))
}

SCALE_LABELS <- c(logodds = "log-odds", probability = "probability")

# One panel per model, each with its own x axis, labelled with the contribution scale, so
# probability-scale (rf) and log-odds contributions are never drawn on one axis.
plot_beeswarm <- function(shap, task, models, top_n = 10, seed = 1) {
  d <- shap[shap$task == task, ]
  if (!nrow(d)) return(NULL)
  imp <- dplyr::summarise(dplyr::group_by(d, .data$model, .data$feature),
                          mean_abs = mean(abs(.data$contribution)), .groups = "drop")
  imp <- dplyr::slice_max(dplyr::group_by(imp, .data$model), .data$mean_abs, n = top_n,
                          with_ties = FALSE)
  d <- dplyr::inner_join(d, dplyr::ungroup(imp), by = c("model", "feature"))
  # colour = feature value as a within-feature percentile (so 0/1 one-hots and continuous
  # features share one scale); NaN (missing, or EBM interaction terms "a & b") -> grey
  d <- dplyr::mutate(dplyr::group_by(d, .data$model, .data$feature),
                     value_pct = dplyr::percent_rank(.data$feature_value))
  d <- as.data.frame(dplyr::ungroup(d))
  d$value_pct[is.na(d$feature_value)] <- NA
  set.seed(seed)
  d <- d[sample(nrow(d)), ]
  d$key <- paste(d$feature, d$model, sep = "___")
  d$offset <- stats::ave(d$contribution, d$key, FUN = beeswarm_offset)
  lv <- unique(d$key[order(d$model, d$mean_abs)])
  d$y <- match(d$key, lv)
  scale_of <- tapply(as.character(d$scale), d$model, function(s) paste(unique(s), collapse = "/"))
  d$panel <- paste0(d$model, " (", ifelse(scale_of[as.character(d$model)] %in% names(SCALE_LABELS),
                                          SCALE_LABELS[scale_of[as.character(d$model)]],
                                          scale_of[as.character(d$model)]), ")")
  d$panel <- factor(d$panel, levels = unique(d$panel[order(factor(d$model, levels = model_levels(models)))]))
  ggplot2::ggplot(d, ggplot2::aes(x = .data$contribution, y = .data$y + .data$offset,
                                  colour = .data$value_pct)) +
    ggplot2::geom_vline(xintercept = 0, colour = NEUTRAL_GREY) +
    ggplot2::geom_point(size = 0.5, alpha = 0.8) +
    ggplot2::facet_wrap(~panel, scales = "free", ncol = 2) +
    ggplot2::scale_y_continuous(breaks = seq_along(lv), labels = within_label(lv),
                                minor_breaks = NULL) +
    ggplot2::scale_colour_gradientn(colours = zissou_continuous(), na.value = NEUTRAL_LIGHT,
                                    name = "Feature value\n(percentile)",
                                    breaks = c(0, 1), labels = c("low", "high")) +
    ggplot2::labs(x = "Contribution to the uncalibrated model output (scale in panel title)", y = NULL,
                  title = paste("Local explanations (SHAP-style):", task_label(task)),
                  caption = sprintf("Up to 1000 test_random rows per model; top %d features per model by mean |contribution|. Grey: missing value or EBM interaction term (a & b). Axes are not comparable across panels.", top_n)) +
    theme_ma685() +
    ggplot2::theme(legend.position = "right")
}

plot_pdp <- function(pdp, task, models, max_features = 9) {
  d <- pdp[pdp$task == task, ]
  if (!nrow(d)) return(NULL)
  freq <- dplyr::count(dplyr::distinct(d, .data$model, .data$feature), .data$feature, name = "k")
  freq <- freq[order(-freq$k, freq$feature), ]
  feats <- utils::head(freq$feature, max_features)
  d <- d[d$feature %in% feats, ]
  d$feature <- factor(d$feature, levels = feats)
  d$model <- factor(d$model, levels = model_levels(models))
  ggplot2::ggplot(d, ggplot2::aes(.data$grid_value, .data$mean_prob, colour = .data$model)) +
    ggplot2::geom_line(linewidth = 0.7) +
    ggplot2::geom_point(size = 0.6) +
    ggplot2::facet_wrap(~feature, scales = "free_x") +
    scale_color_model(models) +
    ggplot2::labs(x = "Feature value", y = "Mean calibrated predicted probability",
                  title = paste("Partial dependence:", task_label(task)),
                  caption = sprintf("Features shown: the %d appearing in the most models' PDP output (each model has its own top <= 8).",
                                    length(feats))) +
    theme_ma685()
}
