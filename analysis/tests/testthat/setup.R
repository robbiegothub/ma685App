# Source the analysis functions (analysis/R/*.R) for the tests.
analysis_dir <- normalizePath(file.path(testthat::test_path(), "..", ".."), winslash = "/")
for (f in list.files(file.path(analysis_dir, "R"), "[.]R$", full.names = TRUE)) source(f)

# Small fake prediction table: n_pat patients with 1-3 visits each.
fake_predictions <- function(n_pat = 300, seed = 1) {
  set.seed(seed)
  visits <- sample(1:3, n_pat, replace = TRUE)
  pid <- rep(sprintf("p%04d", seq_len(n_pat)), visits)
  n <- length(pid)
  x <- rnorm(n)
  y <- rbinom(n, 1, plogis(-1 + 1.5 * x))
  data.frame(task = "ed_admit_triage", model = "logreg", split = "test_random", fold = -1L,
             patient_id = pid, encounter_id = sprintf("e%05d", seq_len(n)),
             index_time = as.POSIXct("2022-01-01", tz = "UTC") + seq_len(n),
             y_true = as.integer(y), y_prob = plogis(-1 + 1.4 * x + rnorm(n, 0, 0.3)),
             sex = sample(c("female", "male"), n, TRUE), race = "white", ethnicity = "not_hispanic",
             insurance = "private", age_band = "45-64", stringsAsFactors = FALSE)
}
