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
  # a class that every event belongs to (no negatives) is dropped from AUPRC too, as in evaluate.py
  Pall <- cbind(a = c(.6, .7, .8), b = c(.4, .3, .2))
  expect_true(is.na(per_class_ovr(c(1L, 1L, 1L), Pall)$auprc[1]))
  expect_true(is.na(macro_auprc(c(1L, 1L, 1L), Pall)))
  expect_equal(macro_auprc(toy_y, cbind(toy_P(), d = 0)), macro_auprc(toy_y, toy_P()))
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
  # ties are broken by class order (stable sort, as np.argsort(-P) in evaluate.py)
  expect_equal(true_class_rank(2L, matrix(c(.5, .5, 0), 1)), 2L)
  expect_equal(true_class_rank(1L, matrix(c(.5, .5, 0), 1)), 1L)
  expect_equal(true_class_rank(c(3L, 3L), matrix(c(.4, .4, .3, .3, .3, .4), 2)), c(3L, 2L))
  # top-1 agrees with the arg-max (first on ties)
  Pt <- rbind(c(.4, .4, .2), c(.2, .4, .4))
  expect_equal(topk_accuracy(c(1L, 3L), Pt, 1), mean(max.col(Pt, ties.method = "first") == c(1L, 3L)))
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
  # bins are [a, b): 0.8 and 0.85 share bin [0.8, 0.9) -> |0.5 - 0.825| = 0.325
  expect_equal(ece_binary(c(0.8, 0.85), c(1, 0)), 0.325)
  # 1.0 is capped into the last bin [0.9, 1.0]
  expect_equal(ece_binary(c(0.9, 1.0), c(1, 1)), 0.05)
  expect_equal(ece_binary(0, 0), 0)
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
  d <- data.frame(split_key = sprintf("p%03d", seq_len(n)), support_prob = runif(n),
                  stringsAsFactors = FALSE)
  d$initial_correct <- rbinom(n, 1, d$support_prob)
  d$agreement_level <- level_from_thresholds(d$support_prob, 0.99, 0.3)  # very few well_supported
  cell <- list(model = "lgbm", split = "test_random", train = "clean", variant = "clean",
               grid = "clean->clean", d = d)
  al <- dx_agreement_levels(list(cell))
  ws <- al[al$level == "well_supported", ]
  expect_true(sum(d$agreement_level == "well_supported") < MIN_CELL)
  expect_equal(ws$suppression, "n<11")
  expect_true(is.na(ws$n) && is.na(ws$correct_rate))
  expect_equal(al$suppression[al$level == "uncertain"], "none")
})

# Two cells of the same events; `messy_ids` gives the second cell raw site patient ids.
boot_cells <- function(noise2 = 1.5, same = FALSE) {
  set.seed(2)
  n <- 300
  key <- sprintf("p%03d", sample.int(200, n, replace = TRUE))
  y <- sample.int(3, n, replace = TRUE)
  prop <- ifelse(runif(n) < 0.8, y, sample.int(3, n, replace = TRUE))
  noise <- matrix(rnorm(n * 3), n)
  mk <- function(sd, pid) {
    Z <- diag(3)[y, ] * 2 + noise * sd
    P <- exp(Z) / rowSums(exp(Z))
    colnames(P) <- c("a", "b", "c")
    s <- P[cbind(seq_len(n), prop)]
    d <- data.frame(patient_id = pid, split_key = key, encounter_id = sprintf("e%03d", seq_len(n)),
                    support_prob = s, initial_correct = as.integer(prop == y),
                    agreement_level = level_from_thresholds(s, 0.6, 0.2), stringsAsFactors = FALSE)
    list(d = d, P = P, y = y)
  }
  raw <- sprintf("SITE-%05d", sample.int(99999, 200))[match(key, unique(key))]
  list(c(list(model = "logreg", split = "test_random", train = "clean", variant = "clean",
              grid = "clean->clean"), mk(1, key)),
       c(list(model = "logreg", split = "test_random", train = "messy", variant = "messy",
              grid = "messy->messy"), mk(if (same) 1 else noise2, raw)))
}

test_that("dx cluster bootstrap gives CIs around the estimates for every cell", {
  bs <- dx_bootstrap_split(boot_cells(), B = 40, seed = 1)
  expect_setequal(unique(bs$metric), DX_METRICS)
  expect_setequal(unique(stats::na.omit(bs$data_variant)), c("clean", "messy"))
  expect_setequal(unique(stats::na.omit(bs$contrast)), "messy->messy - clean->clean")
  core <- bs[bs$metric %in% c("top1_acc", "macro_auroc", "agreement_auroc") & is.na(bs$contrast), ]
  expect_true(all(core$lo <= core$estimate & core$estimate <= core$hi))
  expect_true(all(bs$n_boot[!is.na(bs$estimate)] == 40))
})

test_that("messy - clean contrasts are paired on split_key, not on the raw patient_id", {
  # identical predictions in both cells, but the messy cell has different (raw site) patient_ids:
  # with split_key pairing every resample takes the same people, so every delta is exactly 0
  bs <- dx_bootstrap_split(boot_cells(same = TRUE), B = 30, seed = 4)
  dl <- bs[!is.na(bs$contrast) & !is.na(bs$estimate), ]
  expect_true(nrow(dl) > 0)
  expect_true(all(abs(dl$estimate) < 1e-12 & abs(dl$lo) < 1e-12 & abs(dl$hi) < 1e-12))
})

test_that("normalization tables accept JSON nulls (auto_precision: null, fallback_order: null)", {
  norm <- jsonlite::fromJSON('{"fields": {"labs.value": {"n": 10, "auto": 9, "review": 1, "unmapped": 0,
    "pct_auto": 90, "pct_review": 10, "pct_unmapped": 0, "auto_precision": null}},
    "date_ambiguity": {"site_b.x": {"format": "written month", "order": null, "fallback_order": "MDY",
    "flagged": true}}}', simplifyVector = FALSE)
  t <- dx_normalization_tables(norm)
  expect_equal(nrow(t$fields), 1)
  expect_equal(t$fields$auto_rate, 0.9)
  expect_true(is.na(t$fields$auto_precision))
  expect_equal(nrow(t$dates), 1)
})
