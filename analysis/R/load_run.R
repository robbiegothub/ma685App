# load_run.R -- read one Python run folder (runs/<run_id>/) as described in docs/run_outputs.md.
# R only reads these files; it never refits models.

TASKS  <- c("ed_admit_triage", "readmit30_discharge")
SPLITS <- c("oof", "test_random", "test_temporal")
SUBGROUP_ATTRS <- c("sex", "race", "ethnicity", "insurance", "age_band")
AGE_BANDS <- c("18-44", "45-64", "65-79", "80+")

REQUIRED_COLUMNS <- list(
  predictions = c("task", "model", "split", "fold", "patient_id", "encounter_id", "index_time",
                  "y_true", "y_prob", SUBGROUP_ATTRS),
  metrics = c("task", "model", "split", "metric", "value"),
  global_importance = c("task", "model", "method", "feature", "importance", "importance_sd"),
  shap = c("task", "model", "encounter_id", "feature", "contribution", "feature_value", "scale"),
  pdp = c("task", "model", "feature", "grid_value", "mean_prob")
)
REQUIRED_MANIFEST_FIELDS <- c("run_id", "tasks", "models")

# ---- locating things -------------------------------------------------------------------------

# Walk up from `start` until a folder that looks like the repo root (has analysis/ and
# pyproject.toml or .git) is found.
find_repo_root <- function(start = getwd()) {
  d <- normalizePath(start, winslash = "/", mustWork = FALSE)
  repeat {
    if (dir.exists(file.path(d, "analysis")) &&
        (file.exists(file.path(d, "pyproject.toml")) || dir.exists(file.path(d, ".git")))) {
      return(d)
    }
    parent <- dirname(d)
    if (identical(parent, d)) break
    d <- parent
  }
  stop("Could not find the repo root (a folder with analysis/ and pyproject.toml) above ", start,
       call. = FALSE)
}

# Resolve the run folder.
#   * MA685_RUN_DIR, if set, wins. It may point at one run folder (contains manifest.json) or at a
#     runs/ root. Relative values are resolved against the repo root.
#   * Otherwise the runs root is <repo>/runs.
#   * run_id NULL/"" means "read runs/latest.txt".
resolve_run_dir <- function(run_id = NULL, repo_root = find_repo_root()) {
  env <- Sys.getenv("MA685_RUN_DIR", "")
  runs_root <- file.path(repo_root, "runs")
  if (nzchar(env)) {
    p <- if (grepl("^([A-Za-z]:)?[/\\\\]", env)) env else file.path(repo_root, env)
    p <- normalizePath(p, winslash = "/", mustWork = FALSE)
    if (file.exists(file.path(p, "manifest.json")) && (is.null(run_id) || !nzchar(run_id))) {
      return(p)
    }
    runs_root <- p
  }
  if (is.null(run_id) || !nzchar(run_id)) {
    latest <- file.path(runs_root, "latest.txt")
    if (!file.exists(latest)) {
      stop("No run_id given and ", latest, " does not exist. Pass a run_id, e.g. ",
           "`Rscript analysis/run_analysis.R fake-r-test`.", call. = FALSE)
    }
    run_id <- trimws(readLines(latest, warn = FALSE)[1])
  }
  run_dir <- file.path(runs_root, run_id)
  if (!dir.exists(run_dir)) stop("Run folder not found: ", run_dir, call. = FALSE)
  normalizePath(run_dir, winslash = "/")
}

# ---- validation ------------------------------------------------------------------------------

# Fail clearly when required columns are missing.
validate_columns <- function(df, required, name) {
  if (!is.data.frame(df)) stop(name, " is not a table.", call. = FALSE)
  missing <- setdiff(required, names(df))
  if (length(missing)) {
    stop(sprintf("%s is missing required column(s): %s. Expected (docs/run_outputs.md): %s.",
                 name, paste(missing, collapse = ", "), paste(required, collapse = ", ")),
         call. = FALSE)
  }
  invisible(TRUE)
}

validate_predictions <- function(p) {
  validate_columns(p, REQUIRED_COLUMNS$predictions, "predictions.parquet")
  bad_y <- setdiff(unique(p$y_true), c(0L, 1L))
  if (length(bad_y)) stop("predictions.parquet: y_true must be 0/1; found ",
                          paste(utils::head(bad_y), collapse = ", "), call. = FALSE)
  if (anyNA(p$y_prob) || any(p$y_prob < 0 | p$y_prob > 1)) {
    stop("predictions.parquet: y_prob must be a probability in [0, 1] with no missing values.",
         call. = FALSE)
  }
  unknown_split <- setdiff(unique(p$split), SPLITS)
  if (length(unknown_split)) {
    warning("predictions.parquet: unexpected split value(s): ",
            paste(unknown_split, collapse = ", "), call. = FALSE)
  }
  dup <- duplicated(p[c("task", "model", "split", "encounter_id")])
  if (any(dup)) {
    stop("predictions.parquet: ", sum(dup), " duplicated (task, model, split, encounter_id) rows.",
         call. = FALSE)
  }
  invisible(TRUE)
}

# ---- reading -----------------------------------------------------------------------------------

read_json_file <- function(path, required = TRUE) {
  if (!file.exists(path)) {
    if (required) stop("Missing required file: ", path, call. = FALSE)
    warning("Optional file not found, related outputs will be skipped: ", basename(path),
            call. = FALSE)
    return(NULL)
  }
  jsonlite::read_json(path, simplifyVector = TRUE)
}

read_parquet_file <- function(path, name, required = TRUE) {
  if (!file.exists(path)) {
    if (required) stop("Missing required file: ", path, call. = FALSE)
    warning("Optional file not found, related outputs will be skipped: ", basename(path),
            call. = FALSE)
    return(NULL)
  }
  df <- as.data.frame(arrow::read_parquet(path))
  if (!is.null(REQUIRED_COLUMNS[[name]])) {
    validate_columns(df, REQUIRED_COLUMNS[[name]], basename(path))
  }
  df
}

# Thresholds as a tidy table: task, model, threshold, policy, chosen_on.
thresholds_table <- function(thr) {
  rows <- list()
  for (task in names(thr)) for (model in names(thr[[task]])) {
    t <- thr[[task]][[model]]
    if (is.null(t$threshold)) stop("thresholds.json: no 'threshold' for ", task, "/", model,
                                   call. = FALSE)
    rows[[length(rows) + 1]] <- data.frame(
      task = task, model = model, threshold = as.numeric(t$threshold),
      policy = if (is.null(t$policy)) NA_character_ else as.character(t$policy),
      chosen_on = if (is.null(t$chosen_on)) NA_character_ else as.character(t$chosen_on),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

# Load everything in a run folder into a list.
load_run <- function(run_id = NULL, run_dir = NULL) {
  if (is.null(run_dir)) run_dir <- resolve_run_dir(run_id)
  if (!dir.exists(run_dir)) stop("Run folder not found: ", run_dir, call. = FALSE)
  f <- function(x) file.path(run_dir, x)

  manifest <- read_json_file(f("manifest.json"))
  missing <- setdiff(REQUIRED_MANIFEST_FIELDS, names(manifest))
  if (length(missing)) stop("manifest.json is missing field(s): ", paste(missing, collapse = ", "),
                            call. = FALSE)

  preds <- read_parquet_file(f("predictions.parquet"), "predictions")
  chr <- c("task", "model", "split", "patient_id", "encounter_id", SUBGROUP_ATTRS)
  preds[chr] <- lapply(preds[chr], as.character)
  preds[SUBGROUP_ATTRS] <- lapply(preds[SUBGROUP_ATTRS], function(x) ifelse(is.na(x), "unknown", x))
  preds$y_true <- as.integer(preds$y_true)
  preds$y_prob <- as.numeric(preds$y_prob)
  preds$fold <- as.integer(preds$fold)
  validate_predictions(preds)

  thr_raw <- read_json_file(f("thresholds.json"))
  thr <- thresholds_table(thr_raw)
  need <- unique(preds[c("task", "model")])
  miss_thr <- dplyr::anti_join(need, thr, by = c("task", "model"))
  if (nrow(miss_thr)) {
    stop("thresholds.json has no threshold for: ",
         paste(miss_thr$task, miss_thr$model, sep = "/", collapse = ", "), call. = FALSE)
  }

  run <- list(
    run_id = as.character(manifest$run_id),
    run_dir = normalizePath(run_dir, winslash = "/"),
    manifest = manifest,
    predictions = preds,
    thresholds = thr,
    metrics = read_parquet_file(f("metrics.parquet"), "metrics", required = FALSE),
    params = read_json_file(f("params.json"), required = FALSE),
    global_importance = read_parquet_file(f("global_importance.parquet"), "global_importance",
                                          required = FALSE),
    shap = read_parquet_file(f("shap.parquet"), "shap", required = FALSE),
    pdp = read_parquet_file(f("pdp.parquet"), "pdp", required = FALSE),
    quality = read_json_file(f("quality_report.json"), required = FALSE)
  )
  run$tasks <- intersect(c(TASKS, setdiff(unique(preds$task), TASKS)), unique(preds$task))
  run$models <- model_levels(preds$model)
  run
}
