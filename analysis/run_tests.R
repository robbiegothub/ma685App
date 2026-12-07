# Run the testthat suite:  Rscript analysis/run_tests.R
.analysis_dir <- local({
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  d <- if (length(f)) dirname(normalizePath(f[1], winslash = "/")) else normalizePath(getwd(), winslash = "/")
  if (!file.exists(file.path(d, "renv.lock")) && file.exists(file.path(d, "analysis", "renv.lock"))) {
    d <- file.path(d, "analysis")
  }
  d
})
if (!("renv" %in% loadedNamespaces() &&
      identical(normalizePath(renv::project(), winslash = "/", mustWork = FALSE), .analysis_dir))) {
  setwd(.analysis_dir)
  source(file.path(.analysis_dir, "renv", "activate.R"))
}
res <- testthat::test_dir(file.path(.analysis_dir, "tests", "testthat"), reporter = "summary",
                          stop_on_failure = TRUE)
