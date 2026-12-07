# metrics.R -- fast point metrics used by the bootstrap, calibration and fairness code.

# AUROC via the Mann-Whitney rank statistic (ties count 1/2). NA if only one class.
auroc_fast <- function(y, p) {
  n1 <- sum(y == 1)
  n0 <- length(y) - n1
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- rank(p)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# AUPRC as average precision (step-wise, the same definition as sklearn's
# average_precision_score; tied scores are treated as one threshold).
auprc_ap <- function(y, p) {
  pos <- sum(y == 1)
  if (pos == 0) return(NA_real_)
  o <- order(p, decreasing = TRUE)
  y <- y[o]
  p <- p[o]
  tp <- cumsum(y == 1)
  fp <- cumsum(y == 0)
  last <- c(p[-1] != p[-length(p)], TRUE)
  tp <- tp[last]
  fp <- fp[last]
  precision <- tp / (tp + fp)
  recall <- tp / pos
  sum(diff(c(0, recall)) * precision)
}

brier_score <- function(y, p) mean((p - y)^2)

# Confusion-matrix metrics at a threshold. Positive prediction means y_prob >= threshold
# (assumption; docs/run_outputs.md does not say whether the cut-off is >= or >).
threshold_metrics <- function(y, p, threshold) {
  pred <- p >= threshold
  tp <- sum(pred & y == 1)
  fp <- sum(pred & y == 0)
  fn <- sum(!pred & y == 1)
  tn <- sum(!pred & y == 0)
  div <- function(a, b) if (b > 0) a / b else NA_real_
  c(sensitivity = div(tp, tp + fn), specificity = div(tn, tn + fp),
    ppv = div(tp, tp + fp), npv = div(tn, tn + fn))
}

# The five metrics that get bootstrap CIs.
core_metrics <- function(y, p, threshold) {
  tm <- threshold_metrics(y, p, threshold)
  c(auroc = auroc_fast(y, p), auprc = auprc_ap(y, p), brier = brier_score(y, p),
    sensitivity = unname(tm["sensitivity"]), specificity = unname(tm["specificity"]))
}

# ROC curve points (FPR, TPR), one per distinct threshold.
roc_points <- function(y, p) {
  o <- order(p, decreasing = TRUE)
  y <- y[o]
  p <- p[o]
  last <- c(p[-1] != p[-length(p)], TRUE)
  tp <- cumsum(y == 1)[last]
  fp <- cumsum(y == 0)[last]
  data.frame(fpr = c(0, fp / sum(y == 0)), tpr = c(0, tp / sum(y == 1)))
}

# Precision-recall curve points.
pr_points <- function(y, p) {
  o <- order(p, decreasing = TRUE)
  y <- y[o]
  p <- p[o]
  last <- c(p[-1] != p[-length(p)], TRUE)
  tp <- cumsum(y == 1)[last]
  fp <- cumsum(y == 0)[last]
  data.frame(recall = c(0, tp / sum(y == 1)), precision = c(1, tp / (tp + fp)))
}
