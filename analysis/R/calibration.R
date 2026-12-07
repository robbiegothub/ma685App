# calibration.R -- calibration intercept/slope, binned and loess calibration curves.

clip_prob <- function(p, eps = 1e-6) pmin(pmax(p, eps), 1 - eps)

# Smoothed observed risk as a function of predicted risk (loess of y on p).
loess_curve <- function(y, p, n_grid = 100, span = 0.75, probs = c(0.01, 0.99)) {
  if (length(unique(p)) < 10 || length(unique(y)) < 2) {
    return(data.frame(p = numeric(0), obs = numeric(0)))
  }
  fit <- suppressWarnings(stats::loess(y ~ p, span = span, degree = 2,
                                       control = stats::loess.control(surface = "direct")))
  grid <- seq(stats::quantile(p, probs[1]), stats::quantile(p, probs[2]), length.out = n_grid)
  obs <- suppressWarnings(stats::predict(fit, newdata = data.frame(p = grid)))
  data.frame(p = grid, obs = pmin(pmax(obs, 0), 1))
}

# Calibration-in-the-large (intercept with logit(p) as offset), calibration slope (logistic
# regression of y on logit(p)), observed/expected ratio and the integrated calibration index.
calibration_stats <- function(y, p) {
  if (length(unique(y)) < 2) {
    return(c(cal_intercept = NA_real_, cal_slope = NA_real_, oe_ratio = sum(y) / sum(p),
             ici = NA_real_, mean_pred = mean(p), obs_rate = mean(y)))
  }
  lp <- stats::qlogis(clip_prob(p))
  safe <- function(expr) tryCatch(suppressWarnings(expr), error = function(e) NA_real_)
  intercept <- safe(unname(stats::coef(stats::glm(y ~ 1, offset = lp, family = stats::binomial()))[1]))
  slope <- safe(unname(stats::coef(stats::glm(y ~ lp, family = stats::binomial()))[2]))
  ici <- safe({
    fit <- stats::loess(y ~ p, span = 0.75, degree = 2)
    mean(abs(pmin(pmax(stats::fitted(fit), 0), 1) - p))
  })
  c(cal_intercept = intercept, cal_slope = slope, oe_ratio = sum(y) / sum(p), ici = ici,
    mean_pred = mean(p), obs_rate = mean(y))
}

# Quantile bins of predicted risk with observed rate and Wilson 95% CI.
calibration_bins <- function(y, p, n_bins = 10) {
  bin <- dplyr::ntile(p, n_bins)
  d <- data.frame(bin = bin, y = y, p = p)
  out <- dplyr::summarise(dplyr::group_by(d, .data$bin), n = dplyr::n(), mean_pred = mean(.data$p),
                          events = sum(.data$y), .groups = "drop")
  z <- stats::qnorm(0.975)
  ph <- out$events / out$n
  den <- 1 + z^2 / out$n
  centre <- (ph + z^2 / (2 * out$n)) / den
  half <- z * sqrt(ph * (1 - ph) / out$n + z^2 / (4 * out$n^2)) / den
  out$obs <- ph
  out$lo <- pmax(0, centre - half)
  out$hi <- pmin(1, centre + half)
  as.data.frame(out)
}

# Calibration statistics for every task x model x split.
calibration_table <- function(preds) {
  grp <- split(preds, list(preds$task, preds$model, preds$split), drop = TRUE)
  out <- purrr::map_dfr(grp, function(g) {
    s <- calibration_stats(g$y_true, g$y_prob)
    data.frame(task = g$task[1], model = g$model[1], split = g$split[1], n = nrow(g),
               t(s), check.names = FALSE)
  })
  out$split <- factor(out$split, levels = SPLITS)
  out$model <- factor(out$model, levels = model_levels(out$model))
  out <- out[order(out$task, out$split, out$model), ]
  out$split <- as.character(out$split)
  out$model <- as.character(out$model)
  rownames(out) <- NULL
  out
}

# Calibration plot for one split: decile points (with Wilson CIs) + loess line, one panel per
# task x model.
plot_calibration <- function(preds, split, models, n_bins = 10) {
  d <- preds[preds$split == split, ]
  grp <- split(d, list(d$task, d$model), drop = TRUE)
  bins <- purrr::map_dfr(grp, function(g) cbind(task = g$task[1], model = g$model[1],
                                                calibration_bins(g$y_true, g$y_prob, n_bins)))
  lo <- purrr::map_dfr(grp, function(g) {
    lc <- loess_curve(g$y_true, g$y_prob)
    if (nrow(lc)) cbind(task = g$task[1], model = g$model[1], lc) else NULL
  })
  # square panels: same upper limit on both axes, per task
  lims <- dplyr::summarise(dplyr::group_by(bins, .data$task),
                           lim = min(1, 1.05 * max(c(.data$hi, .data$mean_pred))), .groups = "drop")
  blank <- dplyr::cross_join(lims, data.frame(model = unique(bins$model)))
  blank <- rbind(data.frame(task = blank$task, model = blank$model, x = 0, y = 0),
                 data.frame(task = blank$task, model = blank$model, x = blank$lim, y = blank$lim))
  for (nm in c("bins", "lo", "blank")) {
    tmp <- get(nm)
    tmp$model <- factor(tmp$model, levels = model_levels(models))
    tmp$task <- task_factor(tmp$task)
    assign(nm, tmp)
  }
  ggplot2::ggplot() +
    ggplot2::geom_blank(data = blank, ggplot2::aes(.data$x, .data$y)) +
    ggplot2::geom_abline(linetype = 2, colour = NEUTRAL_GREY) +
    ggplot2::geom_line(data = lo, ggplot2::aes(.data$p, .data$obs, colour = .data$model),
                       linewidth = 0.8) +
    ggplot2::geom_pointrange(data = bins, ggplot2::aes(.data$mean_pred, .data$obs, ymin = .data$lo,
                                                       ymax = .data$hi, colour = .data$model),
                             size = 0.15, linewidth = 0.3) +
    ggplot2::facet_wrap(~ task + model, nrow = length(unique(bins$task)), scales = "free",
                        labeller = ggplot2::labeller(.multi_line = FALSE)) +
    scale_color_model(models, guide = "none") +
    ggplot2::labs(x = "Predicted risk", y = "Observed risk",
                  title = paste("Calibration on", split),
                  caption = sprintf("Points: %d quantile bins of predicted risk with Wilson 95%% CIs. Line: loess smoother. Dashed: perfect calibration.", n_bins)) +
    theme_ma685()
}
