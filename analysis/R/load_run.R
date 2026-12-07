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

# ---- v2 (round 2): the multi-class dx_check task --------------------------------------------------
DX_TASKS <- c("dx_check")
DX_COLUMNS <- c("true_class", "proposed_class", "pred_class", "support_prob", "initial_correct",
                "agreement_level", "top3", "completeness", "data_variant")
AGREEMENT_LEVELS <- c("well_supported", "uncertain", "not_well_supported")
DATA_VARIANTS <- c("clean", "messy")
OUT_OF_SCOPE <- "out_of_scope"
DX_GRID_LEVELS <- c("clean->clean", "messy->messy", "clean->messy")   # train variant -> test variant
OTHER_CLASS <- "other"
REQUIRED_COLUMNS$class_probs <- c("task", "model", "split", "data_variant", "encounter_id", "class",
                                  "prob")
REQUIRED_COLUMNS$clean_vs_messy <- c("task", "model", "train_variant", "test_variant", "metric",
                                     "value")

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

# dx_check rows of predictions.parquet (v2 columns).
validate_dx_predictions <- function(p) {
  validate_columns(p, c(setdiff(REQUIRED_COLUMNS$predictions, c("y_true", "y_prob")), DX_COLUMNS),
                   "predictions.parquet (dx_check rows)")
  fail <- function(...) stop("predictions.parquet (dx_check): ", ..., call. = FALSE)
  if (anyNA(p$true_class)) fail("true_class has ", sum(is.na(p$true_class)), " missing values.")
  if (anyNA(p$proposed_class)) fail("proposed_class has missing values (use 'out_of_scope').")
  bad <- setdiff(unique(p$initial_correct), c(0L, 1L))
  if (length(bad)) fail("initial_correct must be 0/1; found ", paste(utils::head(bad), collapse = ", "))
  sp <- p$support_prob
  if (any(!is.na(sp) & (sp < 0 | sp > 1))) fail("support_prob must be in [0, 1].")
  in_scope <- p$proposed_class != OUT_OF_SCOPE
  if (any(in_scope & is.na(sp))) {
    fail(sum(in_scope & is.na(sp)), " in-scope rows (proposed_class is a modeled group) have no support_prob.")
  }
  if (any(!in_scope & !is.na(sp))) {
    warning("predictions.parquet (dx_check): ", sum(!in_scope & !is.na(sp)),
            " out-of-scope rows have a support_prob; it is ignored.", call. = FALSE)
  }
  bad <- setdiff(unique(stats::na.omit(p$agreement_level)), AGREEMENT_LEVELS)
  if (length(bad)) fail("unknown agreement_level value(s): ", paste(bad, collapse = ", "),
                        ". Allowed: ", paste(AGREEMENT_LEVELS, collapse = ", "), ".")
  if (any(in_scope & is.na(p$agreement_level))) fail("in-scope rows without agreement_level.")
  bad <- setdiff(unique(c(p$data_variant, p$train_variant)), DATA_VARIANTS)
  if (length(bad)) fail("unknown data_variant / train_variant value(s): ", paste(bad, collapse = ", "), ".")
  if (anyNA(p$split_key) || any(p$split_key == "")) fail("split_key has missing values.")
  unknown_split <- setdiff(unique(p$split), SPLITS)
  if (length(unknown_split)) {
    warning("predictions.parquet (dx_check): unexpected split value(s): ",
            paste(unknown_split, collapse = ", "), call. = FALSE)
  }
  dup <- duplicated(p[c("task", "model", "split", "train_variant", "data_variant", "encounter_id")])
  if (any(dup)) fail(sum(dup), " duplicated (task, model, split, train_variant, data_variant, encounter_id) rows.")
  invisible(TRUE)
}

# class_probs.parquet: probabilities in [0, 1] that sum to 1 per encounter.
validate_class_probs <- function(cp, tol = 1e-3) {
  validate_columns(cp, REQUIRED_COLUMNS$class_probs, "class_probs.parquet")
  if (anyNA(cp$prob) || any(cp$prob < 0 | cp$prob > 1)) {
    stop("class_probs.parquet: prob must be in [0, 1] with no missing values.", call. = FALSE)
  }
  if (!"train_variant" %in% names(cp)) cp$train_variant <- cp$data_variant
  key <- paste(cp$task, cp$model, cp$split, cp$train_variant, cp$data_variant, cp$encounter_id, sep = "\r")
  if (anyDuplicated(paste(key, cp$class, sep = "\r"))) {
    stop("class_probs.parquet: duplicated (task, model, split, train_variant, data_variant, encounter_id, class) rows.",
         call. = FALSE)
  }
  s <- rowsum(cp$prob, key, reorder = FALSE)[, 1]
  off <- abs(s - 1) > tol
  if (any(off)) {
    stop(sprintf("class_probs.parquet: probabilities of %d encounter(s) do not sum to 1 (max |sum - 1| = %.4f).",
                 sum(off), max(abs(s - 1))), call. = FALSE)
  }
  invisible(TRUE)
}

# Class order for dx_check: manifest$dx_classes if present, otherwise by frequency of the true
# class (then alphabetical), with `other` last.
dx_class_levels <- function(classes, true_class, manifest = NULL) {
  classes <- unique(as.character(classes))
  given <- manifest$dx_classes
  if (is.list(given)) given <- given[[DX_TASKS[1]]]
  if (!is.null(given)) {
    lv <- intersect(as.character(given), classes)
    return(c(lv, setdiff(classes, lv)))
  }
  freq <- table(factor(true_class, levels = classes))
  lv <- classes[order(-as.numeric(freq), classes)]
  c(setdiff(lv, OTHER_CLASS), intersect(OTHER_CLASS, lv))
}

# decision_support.json -> table of agreement thresholds per model. Accepts the documented flat form
# {"well_supported": p, "uncertain": p, ...} (same thresholds for every model) and, if present, a
# per-model block {"per_model": {model: {"well_supported": p, "uncertain": p}}} that overrides it.
decision_support_table <- function(ds, models) {
  if (is.null(ds)) return(NULL)
  num <- function(x) if (is.null(x)) NA_real_ else as.numeric(x)[1]
  rows <- lapply(models, function(m) {
    pm <- ds$per_model[[m]]
    if (is.null(pm) && !is.null(ds[[m]]) && is.list(ds[[m]])) pm <- ds[[m]]
    src <- if (!is.null(pm)) pm else ds
    data.frame(model = m, well_supported = num(src$well_supported), uncertain = num(src$uncertain),
               source = if (!is.null(pm)) "per_model" else "global",
               derived_on = if (is.null(ds$derived_on)) NA_character_ else as.character(ds$derived_on),
               stringsAsFactors = FALSE)
  })
  do.call(rbind, rows)
}

# Agreement level implied by the thresholds alone (no completeness adjustment).
level_from_thresholds <- function(support, well, uncertain) {
  ifelse(is.na(support), NA_character_,
         ifelse(support >= well, "well_supported",
                ifelse(support >= uncertain, "uncertain", "not_well_supported")))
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

  all_preds <- read_parquet_file(f("predictions.parquet"), "predictions")
  chr <- c("task", "model", "split", "patient_id", "encounter_id", SUBGROUP_ATTRS)
  all_preds[chr] <- lapply(all_preds[chr], as.character)
  all_preds[SUBGROUP_ATTRS] <- lapply(all_preds[SUBGROUP_ATTRS],
                                      function(x) ifelse(is.na(x), "unknown", x))
  all_preds$fold <- as.integer(all_preds$fold)

  # v2: dx_check rows (multi-class) are analysed separately from the binary tasks.
  is_dx <- all_preds$task %in% DX_TASKS
  if ("true_class" %in% names(all_preds)) is_dx <- is_dx | !is.na(all_preds$true_class)
  preds <- all_preds[!is_dx, , drop = FALSE]
  dx_preds <- all_preds[is_dx, , drop = FALSE]
  rm(all_preds)
  if ("data_variant" %in% names(preds)) {
    nonclean <- !is.na(preds$data_variant) & preds$data_variant != "clean"
    if (any(nonclean)) {
      warning(sum(nonclean), " binary-task prediction rows have data_variant != 'clean' and are ignored.",
              call. = FALSE)
      preds <- preds[!nonclean, , drop = FALSE]
    }
  }
  preds$y_true <- as.integer(preds$y_true)
  preds$y_prob <- as.numeric(preds$y_prob)
  rownames(preds) <- NULL
  if (nrow(preds) || !nrow(dx_preds)) validate_predictions(preds)

  thr_raw <- read_json_file(f("thresholds.json"), required = nrow(preds) > 0)
  thr <- if (is.null(thr_raw) || !length(thr_raw)) {
    data.frame(task = character(0), model = character(0), threshold = numeric(0),
               policy = character(0), chosen_on = character(0))
  } else thresholds_table(thr_raw)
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
  run$models <- model_levels(c(preds$model, dx_preds$model))
  run$dx <- if (nrow(dx_preds)) load_dx(dx_preds, run_dir, manifest) else NULL
  run
}

# Read and validate the dx_check part of a run (predictions rows + the v2 files).
load_dx <- function(dx, run_dir, manifest) {
  f <- function(x) file.path(run_dir, x)
  dx_chr <- c("true_class", "proposed_class", "pred_class", "agreement_level", "top3", "data_variant")
  validate_columns(dx, c(setdiff(REQUIRED_COLUMNS$predictions, c("y_true", "y_prob")), DX_COLUMNS),
                   "predictions.parquet (dx_check rows)")
  # split_key pairs the same people across data variants (messy patient_ids are raw site ids);
  # train_variant marks the clean->messy cell. Older v2 runs without them fall back to
  # patient_id / data_variant.
  if (!"split_key" %in% names(dx)) {
    warning("predictions.parquet (dx_check) has no split_key; using patient_id (variants are not paired).",
            call. = FALSE)
    dx$split_key <- dx$patient_id
  }
  if (!"train_variant" %in% names(dx)) {
    warning("predictions.parquet (dx_check) has no train_variant; assuming train_variant = data_variant.",
            call. = FALSE)
    dx$train_variant <- dx$data_variant
  }
  dx_chr <- c(dx_chr, "split_key", "train_variant")
  dx[dx_chr] <- lapply(dx[dx_chr], as.character)
  dx$support_prob <- as.numeric(dx$support_prob)
  dx$initial_correct <- as.integer(dx$initial_correct)
  dx$completeness <- as.numeric(dx$completeness)
  dx$y_true <- NULL
  dx$y_prob <- NULL
  validate_dx_predictions(dx)
  # out-of-scope proposals carry no agreement score
  oos <- dx$proposed_class == OUT_OF_SCOPE
  dx$support_prob[oos] <- NA_real_
  dx$agreement_level[oos] <- NA_character_

  cp <- read_parquet_file(f("class_probs.parquet"), "class_probs", required = TRUE)
  if (!"train_variant" %in% names(cp)) cp$train_variant <- cp$data_variant
  cp <- cp[cp$task %in% unique(dx$task), c(REQUIRED_COLUMNS$class_probs, "train_variant")]
  chr_cp <- c("task", "model", "split", "train_variant", "data_variant", "encounter_id", "class")
  cp[chr_cp] <- lapply(cp[chr_cp], as.character)
  cp$prob <- as.numeric(cp$prob)
  validate_class_probs(cp)
  missing_cls <- setdiff(unique(dx$true_class), unique(cp$class))
  if (length(missing_cls)) {
    stop("class_probs.parquet has no probability column for true class(es): ",
         paste(missing_cls, collapse = ", "), call. = FALSE)
  }

  ds <- read_json_file(f("decision_support.json"), required = FALSE)
  cvm <- read_parquet_file(f("clean_vs_messy.parquet"), "clean_vs_messy", required = FALSE)
  norm <- read_json_file(f("normalization_report.json"), required = FALSE)
  models <- model_levels(dx$model)
  list(
    task = unique(dx$task)[1],
    predictions = dx,
    class_probs = cp,
    classes = dx_class_levels(cp$class, dx$true_class, manifest),
    models = models,
    variants = intersect(DATA_VARIANTS, unique(dx$data_variant[dx$train_variant == dx$data_variant])),
    grids = intersect(DX_GRID_LEVELS, unique(paste(dx$train_variant, dx$data_variant, sep = "->"))),
    splits = intersect(SPLITS, unique(dx$split)),
    decision_support = ds,
    agreement_thresholds = decision_support_table(ds, models),
    clean_vs_messy = cvm,
    normalization = norm
  )
}
