# dx_metrics.R -- point metrics for the multi-class dx_check task (docs/run_outputs.md, v2).
#
# Conventions used throughout:
#   P      numeric matrix, one row per index event, one column per class (colnames = class ids),
#          rows sum to 1 (calibrated class probabilities from class_probs.parquet)
#   y      integer vector, column index of the true class in P (1..K)
#   support, correct, level   support_prob, initial_correct (0/1) and agreement_level of the same
#          events. Agreement metrics only use events with a support_prob (out-of-scope proposals
#          have none and are left out).

DX_METRICS <- c("macro_auroc", "macro_auprc", "brier_multiclass", "log_loss", "ece", "top1_acc",
                "top3_acc", "agreement_auroc", "alert_rate_when_correct",
                "flag_rate_when_incorrect", "precision_well_supported")
DX_METRIC_LABELS <- c(
  macro_auroc = "Macro AUROC", macro_auprc = "Macro AUPRC", brier_multiclass = "Brier (multiclass)",
  log_loss = "Log loss", ece = "ECE (top-label)", top1_acc = "Top-1 accuracy",
  top3_acc = "Top-3 accuracy", agreement_auroc = "Agreement AUROC",
  alert_rate_when_correct = "Alert rate when correct", flag_rate_when_incorrect = "Flag rate when incorrect",
  precision_well_supported = "Precision (well supported)"
)
# Lower is better for these.
DX_LOWER_BETTER <- c("brier_multiclass", "log_loss", "ece", "alert_rate_when_correct")
ECE_BINS <- 10L

# Row-wise maximum and arg-max (first on ties) of a probability matrix.
row_max <- function(P) P[cbind(seq_len(nrow(P)), max.col(P, ties.method = "first"))]

# Probability given to the true class.
p_true_class <- function(y, P) P[cbind(seq_along(y), y)]

# One-vs-rest AUROC / AUPRC for every class column. As in src/ma685/evaluate.py, a class only gets
# values when it has both outcomes (0 < n_pos < n); otherwise both are NA and it is left out of the
# macro means. n_pos = events whose true class is that class.
per_class_ovr <- function(y, P) {
  K <- ncol(P)
  n_pos <- tabulate(y, nbins = K)
  out <- data.frame(class = colnames(P), n_pos = n_pos, auroc = NA_real_, auprc = NA_real_,
                    prevalence = n_pos / length(y), stringsAsFactors = FALSE)
  for (k in which(n_pos > 0 & n_pos < length(y))) {
    yk <- as.integer(y == k)
    out$auroc[k] <- auroc_fast(yk, P[, k])
    out$auprc[k] <- auprc_ap(yk, P[, k])
  }
  out
}

# Macro (unweighted) mean of the one-vs-rest AUROC / AUPRC over classes with both outcomes.
# Same definition as evaluate.py (sklearn roc_auc_score / average_precision_score per class).
ovr_classes <- function(y, K) {
  n_pos <- tabulate(y, nbins = K)
  which(n_pos > 0 & n_pos < length(y))
}
macro_auroc <- function(y, P) {
  ks <- ovr_classes(y, ncol(P))
  if (!length(ks)) return(NA_real_)
  mean(vapply(ks, function(k) auroc_fast(as.integer(y == k), P[, k]), numeric(1)))
}
macro_auprc <- function(y, P) {
  ks <- ovr_classes(y, ncol(P))
  if (!length(ks)) return(NA_real_)
  mean(vapply(ks, function(k) auprc_ap(as.integer(y == k), P[, k]), numeric(1)))
}

# Multiclass Brier score: mean over events of sum_k (p_k - 1[y = k])^2 (range 0-2).
brier_multiclass <- function(y, P) mean(rowSums(P^2) - 2 * p_true_class(y, P) + 1)

# Multiclass log loss (cross-entropy), probabilities clipped at eps as in sklearn.
log_loss_multiclass <- function(y, P, eps = 1e-15) {
  -mean(log(pmin(pmax(p_true_class(y, P), eps), 1)))
}

# Rank of the true class in each row when classes are sorted by decreasing probability with ties
# broken by class (column) order, i.e. a stable sort as np.argsort(-P) in evaluate.py:
# 1 + (classes with a larger probability) + (classes with an equal probability and a lower index).
true_class_rank <- function(y, P) {
  pt <- p_true_class(y, P)
  1L + as.integer(rowSums(P > pt) + rowSums(P == pt & col(P) < y))
}

topk_accuracy <- function(y, P, k = 1) mean(true_class_rank(y, P) <= k)

# Top-k accuracy for k = 1..k_max.
topk_curve <- function(y, P, k_max = 5) {
  r <- true_class_rank(y, P)
  ks <- seq_len(min(k_max, ncol(P)))
  data.frame(k = ks, accuracy = vapply(ks, function(k) mean(r <= k), numeric(1)))
}

# Expected calibration error of a binary probability p for outcome y with equal-width bins
# [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0] (bin = floor(p * n_bins), capped at n_bins - 1, as in
# evaluate.py): sum_b (n_b / n) |mean(y_b) - mean(p_b)|.
ece_binary <- function(p, y, n_bins = ECE_BINS) {
  ok <- !is.na(p) & !is.na(y)
  p <- p[ok]
  y <- y[ok]
  if (!length(p)) return(NA_real_)
  bin <- pmin(n_bins - 1L, pmax(0L, as.integer(floor(p * n_bins))))
  gap <- abs(rowsum(y, bin, reorder = TRUE)[, 1] - rowsum(p, bin, reorder = TRUE)[, 1])
  sum(gap) / length(p)
}

# Top-label ECE (Guo et al. 2017): confidence = max class probability, outcome = arg-max correct.
ece_toplabel <- function(y, P, n_bins = ECE_BINS) {
  pred <- max.col(P, ties.method = "first")
  ece_binary(P[cbind(seq_along(y), pred)], as.numeric(pred == y), n_bins)
}

# Agreement metrics at the stored agreement levels. Rows without support_prob (out of scope) are
# dropped first. Returns NA where the denominator is empty.
agreement_metrics <- function(support, correct, level) {
  ok <- !is.na(support)
  support <- support[ok]
  correct <- correct[ok]
  level <- level[ok]
  rate <- function(x) if (length(x)) mean(x) else NA_real_
  c(agreement_auroc = auroc_fast(correct, support),
    alert_rate_when_correct = rate(level[correct == 1] == "not_well_supported"),
    flag_rate_when_incorrect = rate(level[correct == 0] == "not_well_supported"),
    precision_well_supported = rate(correct[level == "well_supported"]))
}

# All dx_check headline metrics (DX_METRICS) for one set of events.
dx_core_metrics <- function(y, P, support, correct, level) {
  c(macro_auroc = macro_auroc(y, P), macro_auprc = macro_auprc(y, P),
    brier_multiclass = brier_multiclass(y, P), log_loss = log_loss_multiclass(y, P),
    ece = ece_toplabel(y, P), top1_acc = topk_accuracy(y, P, 1), top3_acc = topk_accuracy(y, P, 3),
    agreement_metrics(support, correct, level))
}

# Wilson score interval for x successes out of n.
wilson_ci <- function(x, n, conf = 0.95) {
  z <- stats::qnorm(1 - (1 - conf) / 2)
  ph <- ifelse(n > 0, x / n, NA_real_)
  den <- 1 + z^2 / n
  centre <- (ph + z^2 / (2 * n)) / den
  half <- z * sqrt(ph * (1 - ph) / n + z^2 / (4 * n^2)) / den
  data.frame(lo = pmax(0, centre - half), hi = pmin(1, centre + half))
}

# Observed correctness of the initial diagnosis per agreement level (in-scope events only).
# n / n_patients per level, n_correct, correct_rate with a Wilson 95% CI, and share of in-scope events.
agreement_table <- function(support, correct, level, patient_id = NULL,
                            levels = c("well_supported", "uncertain", "not_well_supported")) {
  ok <- !is.na(support) & !is.na(level)
  if (is.null(patient_id)) patient_id <- seq_along(support)
  d <- data.frame(level = level[ok], correct = correct[ok], pid = patient_id[ok],
                  stringsAsFactors = FALSE)
  out <- data.frame(level = levels, stringsAsFactors = FALSE)
  out$n <- vapply(levels, function(l) sum(d$level == l), numeric(1))
  out$n_patients <- vapply(levels, function(l) length(unique(d$pid[d$level == l])), numeric(1))
  out$n_correct <- vapply(levels, function(l) sum(d$correct[d$level == l]), numeric(1))
  out$correct_rate <- ifelse(out$n > 0, out$n_correct / out$n, NA_real_)
  ci <- wilson_ci(out$n_correct, out$n)
  out$correct_lo <- ci$lo
  out$correct_hi <- ci$hi
  out$share <- out$n / max(1, nrow(d))
  rownames(out) <- NULL
  out
}

# Confusion matrix in long form: true x predicted class, counts and row-normalized proportions.
confusion_long <- function(true_class, pred_class, classes) {
  tab <- table(factor(true_class, levels = classes), factor(pred_class, levels = classes))
  d <- as.data.frame(tab, stringsAsFactors = FALSE)
  names(d) <- c("true_class", "pred_class", "count")
  row_n <- rowSums(tab)
  d$row_n <- as.numeric(row_n[d$true_class])
  d$row_prop <- ifelse(d$row_n > 0, d$count / d$row_n, NA_real_)
  d
}
