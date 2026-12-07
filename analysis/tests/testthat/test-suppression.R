test_that("cells with < 11 patients are fully suppressed", {
  df <- data.frame(level = c("tiny", "ok", "few_events"), n = c(6, 80, 60), n_patients = c(5, 50, 40),
                   n_pos_patients = c(2, 20, 4), n_neg_patients = c(3, 30, 36), n_events = c(2, 25, 4),
                   prevalence = c(0.3, 0.3, 0.07), auroc = c(0.9, 0.8, 0.7), oe_ratio = 1,
                   sensitivity = 0.8, fnr = 0.2, specificity = 0.7, fpr = 0.3, mean_pred = 0.3)
  out <- suppress_small_cells(df)
  expect_equal(out$suppression, c("n<11", "none", "events<11"))
  expect_true(all(is.na(unlist(out[1, c("n", "n_patients", "n_events", "prevalence", "auroc", "mean_pred")]))))
  expect_equal(out$auroc[2], 0.8)
  expect_equal(out$n_patients[2], 50)
  # few events: size kept, outcome-derived values hidden
  expect_equal(out$n_patients[3], 40)
  expect_true(all(is.na(unlist(out[3, c("n_events", "prevalence", "auroc", "sensitivity", "fnr")]))))
  disp <- format_fairness_table(cbind(task = "t", model = "m", attribute = "a", out))
  expect_equal(disp$`n patients`[1], "<11")
})

test_that("subgroup_metrics suppresses a real small subgroup", {
  d <- fake_predictions(n_pat = 300)
  d$sex[d$patient_id %in% unique(d$patient_id)[1:5]] <- "other"   # 5 patients only
  thr <- data.frame(task = "ed_admit_triage", model = "logreg", threshold = 0.3)
  fm <- subgroup_metrics(d, thr, "test_random")
  other <- fm[fm$attribute == "sex" & fm$level == "other", ]
  expect_true(other$suppressed)
  expect_true(is.na(other$n_patients) && is.na(other$auroc))
  big <- fm[fm$attribute == "sex" & fm$level == "female", ]
  expect_false(big$suppressed)
  expect_gte(big$n_patients, MIN_CELL)
})
