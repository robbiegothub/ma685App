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

# ---- v2: dx_check ------------------------------------------------------------------------------

fake_dx_run <- function(dir, mutate_preds = identity, mutate_cp = identity, write_cp = TRUE,
                        with_messy = FALSE) {
  set.seed(7)
  classes <- c("pneumonia", "sepsis", "other")
  n <- 60
  P <- matrix(runif(n * 3), n)
  P <- P / rowSums(P)
  y <- sample.int(3, n, replace = TRUE)
  prop <- ifelse(runif(n) < 0.8, y, sample.int(3, n, replace = TRUE))
  proposed <- ifelse(prop == 3, "out_of_scope", classes[prop])
  support <- ifelse(prop == 3, NA, P[cbind(seq_len(n), prop)])
  bin <- fake_predictions(n_pat = 40)[1:n, ]
  dx <- bin
  dx$task <- "dx_check"
  dx$y_true <- NA_integer_
  dx$y_prob <- NA_real_
  dx$true_class <- classes[y]
  dx$proposed_class <- proposed
  dx$pred_class <- classes[max.col(P)]
  dx$support_prob <- support
  dx$initial_correct <- as.integer(prop == y)
  dx$agreement_level <- level_from_thresholds(support, 0.6, 0.2)
  dx$top3 <- "pneumonia;sepsis;other"
  dx$completeness <- 0.9
  dx$data_variant <- "clean"
  dx$train_variant <- "clean"
  dx$split_key <- dx$patient_id
  bin$data_variant <- "clean"
  cp <- data.frame(task = "dx_check", model = "logreg", split = "test_random", data_variant = "clean",
                   train_variant = "clean", encounter_id = rep(dx$encounter_id, 3),
                   class = rep(classes, each = n), prob = as.vector(P), stringsAsFactors = FALSE)
  if (with_messy) {
    # same people and visits under raw site ids; same split_key
    mx <- dx
    mx$data_variant <- "messy"
    mx$train_variant <- "messy"
    mx$patient_id <- paste0("SITE-", match(dx$patient_id, unique(dx$patient_id)) + 5000)
    mx$encounter_id <- paste0("V", seq_len(n))
    mcp <- cp
    mcp$data_variant <- "messy"
    mcp$train_variant <- "messy"
    mcp$encounter_id <- rep(mx$encounter_id, 3)
    dx <- dplyr::bind_rows(dx, mx)
    cp <- rbind(cp, mcp)
  }
  preds <- mutate_preds(dplyr::bind_rows(bin, dx))
  write_run(dir, preds)
  if (write_cp) arrow::write_parquet(mutate_cp(cp), file.path(dir, "class_probs.parquet"))
  jsonlite::write_json(list(well_supported = 0.6, uncertain = 0.2, derived_on = "oof"),
                       file.path(dir, "decision_support.json"), auto_unbox = TRUE)
  dir
}

test_that("load_run reads v2 dx_check rows next to the binary task", {
  dir <- fake_dx_run(file.path(tempdir(), "run-dx-ok"))
  run <- suppressWarnings(load_run(run_dir = dir))
  expect_equal(run$tasks, "ed_admit_triage")                  # binary pipeline unchanged
  expect_true(all(!is.na(run$predictions$y_prob)))
  expect_false(is.null(run$dx))
  expect_equal(run$dx$task, "dx_check")
  expect_equal(nrow(run$dx$predictions), 60)
  expect_equal(run$dx$classes[length(run$dx$classes)], "other")
  expect_true(all(is.na(run$dx$predictions$support_prob[run$dx$predictions$proposed_class == "out_of_scope"])))
  expect_equal(run$dx$agreement_thresholds$well_supported, 0.6)
  cells <- dx_cells(run$dx)
  expect_equal(length(cells), 1)
  expect_equal(dim(cells[[1]]$P), c(60L, 3L))
  expect_equal(unname(rowSums(cells[[1]]$P)), rep(1, 60))
})

test_that("load_run validates the v2 columns and files", {
  dir <- fake_dx_run(file.path(tempdir(), "run-dx-nocol"), mutate_preds = function(p) {
    p$support_prob <- NULL
    p$agreement_level <- NULL
    p
  })
  expect_error(suppressWarnings(load_run(run_dir = dir)),
               "is missing required column(s): support_prob, agreement_level", fixed = TRUE)

  dir <- fake_dx_run(file.path(tempdir(), "run-dx-badlevel"), mutate_preds = function(p) {
    p$agreement_level[p$task == "dx_check" & !is.na(p$agreement_level)][1] <- "maybe"
    p
  })
  expect_error(suppressWarnings(load_run(run_dir = dir)), "unknown agreement_level value(s): maybe",
               fixed = TRUE)

  dir <- fake_dx_run(file.path(tempdir(), "run-dx-badcorrect"), mutate_preds = function(p) {
    p$initial_correct[p$task == "dx_check"][1] <- 2L
    p
  })
  expect_error(suppressWarnings(load_run(run_dir = dir)), "initial_correct must be 0/1")

  dir <- fake_dx_run(file.path(tempdir(), "run-dx-badsum"), mutate_cp = function(cp) {
    cp$prob[1] <- cp$prob[1] + 0.2
    cp
  })
  expect_error(suppressWarnings(load_run(run_dir = dir)), "do not sum to 1")

  dir <- fake_dx_run(file.path(tempdir(), "run-dx-nocp"), write_cp = FALSE)
  unlink(file.path(dir, "class_probs.parquet"))
  expect_error(suppressWarnings(load_run(run_dir = dir)), "Missing required file: .*class_probs.parquet")
})

test_that("load_run handles split_key / train_variant (v2 review round)", {
  # messy rows with raw site ids pair with clean rows through split_key
  dir <- fake_dx_run(file.path(tempdir(), "run-dx-messy"), with_messy = TRUE)
  run <- suppressWarnings(load_run(run_dir = dir))
  expect_equal(run$dx$variants, c("clean", "messy"))
  expect_equal(run$dx$grids, c("clean->clean", "messy->messy"))
  cells <- dx_cells(run$dx)
  expect_equal(length(cells), 2)
  expect_false(any(cells[[1]]$d$patient_id %in% cells[[2]]$d$patient_id))
  expect_setequal(cells[[1]]$d$split_key, cells[[2]]$d$split_key)
  bs <- dx_bootstrap_split(cells, B = 20, seed = 1)
  dl <- bs[!is.na(bs$contrast) & !is.na(bs$estimate), ]
  expect_true(all(abs(dl$lo) < 1e-12 & abs(dl$hi) < 1e-12))   # identical predictions -> delta 0

  # older v2 runs without the columns: fall back with a warning
  dir <- fake_dx_run(file.path(tempdir(), "run-dx-nokey"), mutate_preds = function(p) {
    p$split_key <- NULL
    p$train_variant <- NULL
    p
  })
  expect_warning(run <- load_run(run_dir = dir), "no split_key")
  expect_equal(run$dx$predictions$split_key, run$dx$predictions$patient_id)
  expect_true(all(run$dx$predictions$train_variant == run$dx$predictions$data_variant))

  # missing split_key values fail clearly
  dir <- fake_dx_run(file.path(tempdir(), "run-dx-nakey"), mutate_preds = function(p) {
    p$split_key[p$task == "dx_check"][3] <- NA
    p
  })
  expect_error(suppressWarnings(load_run(run_dir = dir)), "split_key has missing values")
})
