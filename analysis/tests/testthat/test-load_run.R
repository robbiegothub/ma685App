write_run <- function(dir, preds) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  jsonlite::write_json(list(run_id = basename(dir), tasks = "ed_admit_triage", models = "logreg"),
                       file.path(dir, "manifest.json"), auto_unbox = TRUE)
  jsonlite::write_json(list(ed_admit_triage = list(logreg = list(threshold = 0.3, policy = "x",
                                                                 chosen_on = "oof"))),
                       file.path(dir, "thresholds.json"), auto_unbox = TRUE)
  arrow::write_parquet(preds, file.path(dir, "predictions.parquet"))
  dir
}

test_that("validate_columns names the missing columns", {
  expect_error(validate_columns(data.frame(a = 1), c("a", "b", "c"), "x.parquet"),
               "x.parquet is missing required column(s): b, c", fixed = TRUE)
  expect_true(validate_columns(data.frame(a = 1, b = 2), c("a", "b"), "x"))
})

test_that("load_run reads a minimal valid run (optional files missing -> warnings)", {
  dir <- write_run(file.path(tempdir(), "run-ok"), fake_predictions())
  run <- suppressWarnings(load_run(run_dir = dir))
  expect_equal(run$run_id, "run-ok")
  expect_equal(run$tasks, "ed_admit_triage")
  expect_null(run$shap)
  expect_equal(run$thresholds$threshold, 0.3)
})

test_that("load_run fails clearly when prediction columns are missing", {
  p <- fake_predictions()
  p$y_prob <- NULL
  p$age_band <- NULL
  dir <- write_run(file.path(tempdir(), "run-bad"), p)
  expect_error(suppressWarnings(load_run(run_dir = dir)),
               "predictions.parquet is missing required column(s): y_prob, age_band", fixed = TRUE)
})

test_that("load_run rejects invalid values and missing thresholds", {
  p <- fake_predictions()
  p$y_prob[1] <- 1.5
  dir <- write_run(file.path(tempdir(), "run-badprob"), p)
  expect_error(suppressWarnings(load_run(run_dir = dir)), "y_prob must be a probability")
  p <- fake_predictions()
  p$model <- "rf"
  dir <- write_run(file.path(tempdir(), "run-nothr"), p)
  expect_error(suppressWarnings(load_run(run_dir = dir)), "thresholds.json has no threshold for")
})
