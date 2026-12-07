test_that("auroc_fast agrees with pROC", {
  d <- fake_predictions()
  r <- pROC::roc(d$y_true, d$y_prob, levels = c(0, 1), direction = "<", quiet = TRUE)
  expect_equal(auroc_fast(d$y_true, d$y_prob), as.numeric(pROC::auc(r)), tolerance = 1e-10)
  expect_true(is.na(auroc_fast(c(1, 1), c(0.2, 0.3))))
})

test_that("cluster bootstrap CI contains the point estimate", {
  d <- fake_predictions()
  stat_fn <- function(w) core_metrics(w$y_true, w$y_prob, threshold = 0.3)
  bs <- cluster_bootstrap(d, stat_fn, B = 200, seed = 42)
  expect_setequal(bs$stat, CI_METRICS)
  expect_true(all(bs$lo <= bs$estimate & bs$estimate <= bs$hi))
  expect_true(all(bs$hi > bs$lo))
  expect_true(all(bs$n_boot == 200))
})

test_that("cluster bootstrap resamples whole patients", {
  d <- fake_predictions(n_pat = 50)
  seen <- list()
  stat_fn <- function(w) {
    # every resampled patient must appear with all of its original rows
    counts <- table(w$patient_id) / table(d$patient_id)[names(table(w$patient_id))]
    c(whole = as.numeric(all(counts == round(counts))))
  }
  bs <- cluster_bootstrap(d, stat_fn, B = 20, seed = 1)
  expect_equal(bs$lo, 1)
})
