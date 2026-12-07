# Tests for the dx_check (multi-class) metric functions.

toy_P <- function() {
  P <- rbind(c(.7, .2, .1), c(.5, .3, .2), c(.2, .6, .2), c(.3, .4, .3), c(.1, .3, .6), c(.5, .2, .3))
  colnames(P) <- c("a", "b", "c")
  P
}
toy_y <- c(1L, 1L, 2L, 2L, 3L, 3L)

test_that("macro AUROC matches a hand-computed toy example", {
  P <- toy_P()
  # class a: positives .7,.5 vs negatives .2,.3,.1,.5 -> (4 + 3.5) / 8 = 0.9375 (tie counts 1/2)
  # class b: positives .6,.4 vs negatives .2,.3,.3,.2 -> 1
  # class c: positives .6,.3 vs negatives .1,.2,.2,.3 -> (4 + 3.5) / 8 = 0.9375
  pc <- per_class_ovr(toy_y, P)
  expect_equal(pc$auroc, c(0.9375, 1, 0.9375))
  expect_equal(macro_auroc(toy_y, P), (0.9375 + 1 + 0.9375) / 3)
  # each one-vs-rest value agrees with pROC
  for (k in 1:3) {
    r <- pROC::roc(as.integer(toy_y == k), P[, k], levels = c(0, 1), direction = "<", quiet = TRUE)
    expect_equal(pc$auroc[k], as.numeric(pROC::auc(r)))
  }
  # a class without positives is left out of the macro mean
  P4 <- cbind(P, d = 0)
  expect_true(is.na(per_class_ovr(toy_y, P4)$auroc[4]))
  expect_equal(macro_auroc(toy_y, P4), macro_auroc(toy_y, P))
  # perfect separation -> 1
  expect_equal(macro_auroc(1:3, diag(3)), 1)
})

test_that("macro AUPRC, Brier and log loss behave on simple cases", {
  expect_equal(macro_auprc(1:3, diag(3)), 1)
  expect_equal(brier_multiclass(1:3, diag(3)), 0)
  expect_equal(log_loss_multiclass(1:3, diag(3)), 0)
  U <- matrix(1 / 3, 3, 3)
  expect_equal(brier_multiclass(1:3, U), 2 / 3)       # (2/3)^2 + 2 * (1/3)^2
  expect_equal(log_loss_multiclass(1:3, U), log(3))
})

test_that("top-k accuracy counts the true class among the k most probable", {
  P <- toy_P()
  # ranks of the true class: 1, 1, 1, 1, 1, 2  (row 6: c = .3 is below a = .5)
  expect_equal(true_class_rank(toy_y, P), c(1L, 1L, 1L, 1L, 1L, 2L))
  expect_equal(topk_accuracy(toy_y, P, 1), 5 / 6)
  expect_equal(topk_accuracy(toy_y, P, 2), 1)
  # ties count in the event's favour
  expect_equal(true_class_rank(2L, matrix(c(.5, .5, 0), 1)), 1L)
  tk <- topk_curve(toy_y, P, k_max = 5)
  expect_equal(tk$k, 1:3)                              # capped at the number of classes
  expect_true(all(diff(tk$accuracy) >= 0))
  expect_equal(tk$accuracy[3], 1)
})

test_that("ECE is ~0 on perfectly calibrated data and large when miscalibrated", {
  # exact construction: confidence 0.75 with 75% correct, confidence 0.85 with 85% correct
  P <- rbind(matrix(c(.75, .25), 4, 2, byrow = TRUE), matrix(c(.15, .85), 20, 2, byrow = TRUE))
  y <- c(1, 1, 1, 2, rep(2, 17), rep(1, 3))
  expect_equal(ece_toplabel(y, P), 0)
  # simulated: outcome drawn with probability = confidence
  set.seed(1)
  p <- runif(2e5)
  expect_lt(ece_binary(p, rbinom(length(p), 1, p)), 0.01)
  # badly miscalibrated
  expect_equal(ece_binary(rep(0.9, 100), rep(0, 100)), 0.9)
})

test_that("agreement metrics and the agreement table count the right events", {
  support <- c(.9, .8, .7, .4, .3, .1, .05, NA)
  correct <- c(1, 1, 0, 1, 0, 1, 0, 1)
  level <- c("well_supported", "well_supported", "well_supported", "uncertain", "uncertain",
             "not_well_supported", "not_well_supported", NA)
  am <- agreement_metrics(support, correct, level)
  # the NA (out of scope) row is dropped
  expect_equal(am[["alert_rate_when_correct"]], 1 / 4)     # correct: .9 .8 .4 .1 -> one not_well
  expect_equal(am[["flag_rate_when_incorrect"]], 1 / 3)    # incorrect: .7 .3 .05 -> one not_well
  expect_equal(am[["precision_well_supported"]], 2 / 3)
  expect_equal(am[["agreement_auroc"]], auroc_fast(correct[1:7], support[1:7]))

  at <- agreement_table(support, correct, level, patient_id = c("p1", "p1", "p2", "p3", "p4", "p5", "p6", "p7"))
  expect_equal(at$level, AGREEMENT_LEVELS)
  expect_equal(at$n, c(3, 2, 2))
  expect_equal(at$n_patients, c(2, 2, 2))
  expect_equal(at$n_correct, c(2, 1, 1))
  expect_equal(at$correct_rate, c(2 / 3, 1 / 2, 1 / 2))
  expect_equal(sum(at$share), 1)
  expect_true(all(at$correct_lo <= at$correct_rate & at$correct_rate <= at$correct_hi))
})

test_that("dx agreement-level table suppresses small cells", {
  set.seed(3)
  n <- 400
  d <- data.frame(patient_id = sprintf("p%03d", seq_len(n)), support_prob = runif(n),
                  stringsAsFactors = FALSE)
  d$initial_correct <- rbinom(n, 1, d$support_prob)
  d$agreement_level <- level_from_thresholds(d$support_prob, 0.99, 0.3)  # very few well_supported
  cell <- list(model = "lgbm", split = "test_random", variant = "clean", d = d)
  al <- dx_agreement_levels(list(cell))
  ws <- al[al$level == "well_supported", ]
  expect_true(sum(d$agreement_level == "well_supported") < MIN_CELL)
  expect_equal(ws$suppression, "n<11")
  expect_true(is.na(ws$n) && is.na(ws$correct_rate))
  expect_equal(al$suppression[al$level == "uncertain"], "none")
})

test_that("dx cluster bootstrap gives CIs around the estimates for every cell", {
  set.seed(2)
  n <- 300
  pid <- sprintf("p%03d", sample.int(200, n, replace = TRUE))
  y <- sample.int(3, n, replace = TRUE)
  mk <- function(noise) {
    Z <- diag(3)[y, ] * 2 + matrix(rnorm(n * 3, 0, noise), n)
    P <- exp(Z) / rowSums(exp(Z))
    colnames(P) <- c("a", "b", "c")
    prop <- ifelse(runif(n) < 0.8, y, sample.int(3, n, replace = TRUE))
    s <- P[cbind(seq_len(n), prop)]
    d <- data.frame(patient_id = pid, encounter_id = sprintf("e%03d", seq_len(n)), support_prob = s,
                    initial_correct = as.integer(prop == y),
                    agreement_level = level_from_thresholds(s, 0.6, 0.2), stringsAsFactors = FALSE)
    list(d = d, P = P, y = y)
  }
  cells <- list(c(list(model = "logreg", split = "test_random", variant = "clean"), mk(1)),
                c(list(model = "logreg", split = "test_random", variant = "messy"), mk(1.5)))
  bs <- dx_bootstrap_split(cells, B = 40, seed = 1)
  expect_setequal(unique(bs$metric), DX_METRICS)
  expect_setequal(unique(bs$data_variant), c("clean", "messy", "messy_minus_clean"))
  core <- bs[bs$metric %in% c("top1_acc", "macro_auroc", "agreement_auroc"), ]
  expect_true(all(core$lo <= core$estimate & core$estimate <= core$hi))
  expect_true(all(bs$n_boot[!is.na(bs$estimate)] == 40))
})
