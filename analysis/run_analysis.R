# run_analysis.R -- entry point of the R side.
#
#   Rscript analysis/run_analysis.R [run_id] [--B=500] [--seed=685] [--no-report]
#
# Reads runs/<run_id>/ (default: the id in runs/latest.txt; MA685_RUN_DIR overrides the location),
# writes figures (300-dpi PNG) and tables to analysis/output/<run_id>/ and renders report.Rmd to
# analysis/output/<run_id>/report.html. Never refits a model.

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
for (f in list.files(file.path(.analysis_dir, "R"), "\\.R$", full.names = TRUE)) source(f)

# ---- arguments ---------------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[1]) else default
}
B <- as.integer(opt("B", Sys.getenv("MA685_BOOT_B", "500")))
SEED <- as.integer(opt("seed", "685"))
make_report <- !"--no-report" %in% args
pos <- args[!grepl("^--", args)]
run_id_arg <- if (length(pos)) pos[1] else NULL

t_start <- Sys.time()
run <- load_run(run_id_arg)
out_dir <- file.path(.analysis_dir, "output", run$run_id)
fig_dir <- file.path(out_dir, "figures")
tab_dir <- file.path(out_dir, "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)
message(sprintf("Run %s (%s): %d binary prediction rows (tasks: %s), %d dx_check rows, models: %s",
                run$run_id, run$run_dir, nrow(run$predictions), paste(run$tasks, collapse = ", "),
                if (is.null(run$dx)) 0L else nrow(run$dx$predictions), paste(run$models, collapse = ", ")))

figures <- character(0)
fig <- function(plot, name, width = 8, height = 5) {
  if (is.null(plot)) return(invisible(NULL))
  path <- file.path(fig_dir, paste0(name, ".png"))
  save_fig(plot, path, width = width, height = height)
  figures <<- c(figures, path)
  message("  figure: ", basename(path))
  invisible(path)
}
write_tab <- function(df, name) {
  if (is.null(df) || !nrow(df)) return(invisible(NULL))
  readr::write_csv(df, file.path(tab_dir, paste0(name, ".csv")), na = "")
  invisible(df)
}
failures <- character(0)
section <- function(name, expr) {
  message("== ", name)
  tryCatch(expr, error = function(e) {
    failures <<- c(failures, sprintf("%s: %s", name, conditionMessage(e)))
    message("!! ", name, " failed: ", conditionMessage(e))
  })
}

splits_present <- intersect(SPLITS, unique(run$predictions$split))
test_splits <- intersect(c("test_random", "test_temporal"), splits_present)
preds <- run$predictions
models <- run$models
has_binary <- length(run$tasks) > 0
dx <- run$dx
dx_info <- NULL
dx_cmp <- NULL

# ---- 0. dx_check (primary, multi-class) ----------------------------------------------------------
# `cells` holds every (model, split, train -> test) block, including clean->messy; `cells_main` only
# the blocks trained and tested on the same data variant, used for everything except the
# bootstrap comparison and the clean-vs-messy grid. Patients = split_key throughout.
if (!is.null(dx)) {
  dx_models <- dx$models
  section("dx_check: setup and consistency checks", {
    cells <- dx_cells(dx)
    cells_main <- cell_select(cells, grid = c("clean->clean", "messy->messy"))
    write_tab(dx$agreement_thresholds, "dx_agreement_thresholds")
    warn_below <- dx$decision_support$completeness_warn_below %||% 0.6
    write_tab(dx_consistency(cells, dx$agreement_thresholds, warn_below), "dx_consistency")
    cls <- dx$predictions[dx$predictions$model == dx_models[1] &
                            dx$predictions$train_variant == dx$predictions$data_variant, ]
    cls <- dplyr::summarise(dplyr::group_by(cls, .data$split, .data$data_variant, .data$true_class),
                            n = dplyr::n(), n_patients = dplyr::n_distinct(.data$split_key),
                            .groups = "drop")
    cls$n[cls$n_patients < MIN_CELL] <- NA
    cls$n_patients[cls$n_patients < MIN_CELL] <- NA
    write_tab(as.data.frame(cls), "dx_class_distribution")
  })

  section("dx_check: model comparison (cluster bootstrap)", {
    dx_cmp <- dx_compare(dx, cells, B = B, seed = SEED)
    write_tab(dx_cmp$long, "dx_comparison_long")
    write_tab(dx_cmp$table, "dx_comparison_table")
    write_tab(dx_cmp$long[!is.na(dx_cmp$long$contrast), ], "dx_contrasts_bootstrap")
    write_dx_comparison_markdown(dx_cmp$table, file.path(tab_dir, "dx_comparison_table.md"), B,
                                 dx$agreement_thresholds)
    dxc <- dx_crosscheck(dx_cmp$long, run$metrics, dx$clean_vs_messy, dx$task)
    write_tab(dxc, "dx_python_metrics_crosscheck")
    if (!is.null(dxc) && nrow(dxc) && max(dxc$abs_diff, na.rm = TRUE) > 1e-6) {
      warning(sprintf("dx_check: R point estimates differ from the Python values by up to %.4g (see dx_python_metrics_crosscheck.csv).",
                      max(dxc$abs_diff, na.rm = TRUE)), call. = FALSE)
    }
    for (v in dx$variants) fig(plot_dx_forest(dx_cmp$long, dx_models, v), paste0("dx_forest_", v), 11, 7)
    dm <- dx_default_model(dx, run$manifest, dx_cmp$long)
    dx_info <- list(task = dx$task, default_model = dm$model, default_model_how = dm$how,
                    classes = dx$classes, variants = dx$variants, grids = dx$grids)
  })

  section("dx_check: reliability of support_prob", {
    write_tab(dx_support_calibration(cells_main), "dx_support_calibration")
    for (s in intersect(c("test_random", "test_temporal"), dx$splits)) for (v in dx$variants) {
      fig(plot_dx_reliability(cells_main, s, v, dx_models, dx$agreement_thresholds),
          sprintf("dx_reliability_%s_%s", v, s), 11, 3.8)
    }
  })

  section("dx_check: agreement levels", {
    al <- dx_agreement_levels(cells_main)
    write_tab(al, "dx_agreement_levels")
    for (v in dx$variants) fig(plot_dx_agreement_levels(al, "test_random", v, dx_models),
                               paste0("dx_agreement_levels_", v, "_test_random"), 10, 4.2)
  })

  section("dx_check: per-class metrics and confusion matrix", {
    pc <- dx_per_class(cells_main)
    write_tab(pc, "dx_per_class")
    fig(plot_dx_per_class(pc, "test_random", "clean", dx_models, dx$classes),
        "dx_per_class_clean_test_random", 10, 5.5)
    dm <- if (!is.null(dx_info)) dx_info$default_model else dx_default_model(dx, run$manifest)$model
    cms <- dplyr::bind_rows(lapply(cell_select(cells_main, model = dm), dx_confusion, classes = dx$classes))
    write_tab(cms, "dx_confusion_default_model")
    for (v in dx$variants) {
      cm <- cms[cms$split == "test_random" & cms$data_variant == v, ]
      if (nrow(cm)) fig(plot_dx_confusion(cm, dx$classes), paste0("dx_confusion_", dm, "_", v, "_test_random"),
                        8.5, 7)
    }
  })

  section("dx_check: top-k accuracy", {
    tk <- dx_topk(cells_main)
    write_tab(tk, "dx_topk")
    for (s in intersect(c("test_random", "test_temporal"), dx$splits)) {
      fig(plot_dx_topk(tk, s, dx_models), paste0("dx_topk_", s), 9, 4.2)
    }
  })

  section("dx_check: subgroups", {
    combos <- list(c("test_random", "clean"), c("test_temporal", "clean"), c("test_random", "messy"))
    dfm <- dplyr::bind_rows(lapply(combos, function(cv) {
      if (cv[1] %in% dx$splits && cv[2] %in% dx$variants) dx_subgroup_metrics(cells_main, cv[1], cv[2])
    }))
    write_tab(dfm, "dx_fairness_subgroups")
    fig(plot_dx_fairness(dfm[dfm$split == "test_random" & dfm$data_variant == "clean", ], dx_models),
        "dx_fairness_clean_test_random", 12, 9)
  })

  section("dx_check: clean vs messy and normalization", {
    cvm_tab <- dx_clean_vs_messy_table(dx$clean_vs_messy, dx$task,
                                       long = if (!is.null(dx_cmp)) dx_cmp$long else NULL)
    write_tab(cvm_tab, "dx_clean_vs_messy")
    if (!is.null(cvm_tab)) for (s in intersect(c("test_random", "test_temporal"), unique(cvm_tab$split))) {
      fig(plot_dx_clean_vs_messy(cvm_tab, dx_models, s), paste0("dx_clean_vs_messy_", s), 11, 6)
    }
    nt <- dx_normalization_tables(dx$normalization)
    if (!is.null(nt)) {
      write_tab(nt$fields, "dx_normalization_fields")
      write_tab(nt$accuracy, "dx_normalization_accuracy")
      if (is.data.frame(nt$unmapped_terms)) write_tab(nt$unmapped_terms, "dx_normalization_unmapped_terms")
      if (is.data.frame(nt$dates)) write_tab(nt$dates, "dx_normalization_dates")
      write_tab(nt$flat, "dx_normalization_flat")
      fig(plot_dx_normalization(nt$fields), "dx_normalization", 8, 4)
    }
  })
}

# ---- 1. model comparison -----------------------------------------------------------------------
if (has_binary) section("Model comparison (cluster bootstrap + DeLong)", {
  cmp <- compare_models(run, B = B, seed = SEED)
  write_tab(cmp$long, "comparison_long")
  write_tab(cmp$table, "comparison_table")
  write_tab(cmp$delong, "delong_vs_logreg")
  write_comparison_markdown(cmp$table, file.path(tab_dir, "comparison_table.md"), B)
  xc <- crosscheck_python_metrics(cmp$long, run$metrics)
  write_tab(xc, "python_metrics_crosscheck")
  if (!is.null(xc) && nrow(xc) && max(xc$abs_diff, na.rm = TRUE) > 1e-3) {
    warning(sprintf("R point estimates differ from metrics.parquet by up to %.4f (see python_metrics_crosscheck.csv).",
                    max(xc$abs_diff, na.rm = TRUE)), call. = FALSE)
  }
  fig(plot_metric_forest(cmp$long, "auroc", models), "auroc_forest", 9, 6)
  fig(plot_metric_forest(cmp$long, "brier", models), "brier_forest", 9, 6)
})

if (has_binary) section("ROC / PR curves", {
  for (s in test_splits) fig(plot_roc_pr(preds, s, models), paste0("roc_pr_", s), 9, 9)
})

# ---- 2. calibration ----------------------------------------------------------------------------
if (has_binary) section("Calibration", {
  write_tab(calibration_table(preds), "calibration")
  for (s in splits_present) fig(plot_calibration(preds, s, models), paste0("calibration_", s), 11, 6)
})

# ---- 3. decision curves ------------------------------------------------------------------------
if (has_binary) section("Decision curves", {
  dc <- dplyr::bind_rows(lapply(test_splits, function(s) decision_curve_data(preds, s, models)))
  write_tab(dc, "decision_curves")
  for (s in test_splits) fig(plot_decision_curves(dc[dc$split == s, ], models),
                             paste0("decision_curves_", s), 10, 5)
})

# ---- 4. fairness -------------------------------------------------------------------------------
if (has_binary) section("Fairness / subgroups", {
  fm <- dplyr::bind_rows(lapply(test_splits, function(s) subgroup_metrics(preds, run$thresholds, s)))
  write_tab(fm, "fairness_subgroups")
  fr <- fm[fm$split == "test_random", ]
  for (task in run$tasks) {
    fig(plot_fairness(fr[fr$task == task, ], task, models), paste0("fairness_", task), 11, 9)
    for (a in SUBGROUP_ATTRS) {
      fig(plot_subgroup_calibration(preds, fr, task, a, "test_random", models),
          paste0("subgroup_calibration_", task, "_", a), 11, 3.8)
    }
  }
})

# ---- 5. explanations ---------------------------------------------------------------------------
if (has_binary) section("Explanations", {
  for (task in run$tasks) {
    if (!is.null(run$global_importance)) {
      fig(plot_importance_permutation(run$global_importance, task, models),
          paste0("importance_permutation_", task), 8, 6)
      fig(plot_importance_by_model(run$global_importance, task, models),
          paste0("importance_by_model_", task), 11, 11)
    }
    if (!is.null(run$shap)) fig(plot_beeswarm(run$shap, task, models), paste0("shap_beeswarm_", task), 11, 8)
    if (!is.null(run$pdp)) fig(plot_pdp(run$pdp, task, models), paste0("pdp_", task), 10, 7)
  }
})

# ---- 6. run metadata ---------------------------------------------------------------------------
section("Run metadata", {
  if (!is.null(run$quality)) {
    q <- run$quality
    rows <- list()
    for (tbl in names(q)) for (issue in names(q[[tbl]])) {
      rows[[length(rows) + 1]] <- data.frame(section = tbl, item = issue,
                                             count = as.numeric(q[[tbl]][[issue]]))
    }
    write_tab(dplyr::bind_rows(rows), "quality_report")
  }
  write_tab(run$thresholds, "thresholds")
  info <- list(run_id = run$run_id, run_dir = run$run_dir, bootstrap_B = B, seed = SEED,
               analysed_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
               r_version = R.version.string, manifest = run$manifest,
               dx = dx_info, figures = basename(figures), failures = failures)
  jsonlite::write_json(info, file.path(out_dir, "analysis_info.json"), auto_unbox = TRUE,
                       pretty = TRUE, digits = NA)
})

# ---- 7. report ---------------------------------------------------------------------------------
# rmarkdown needs pandoc. Look on PATH, then RSTUDIO_PANDOC, then the copies bundled with
# RStudio / Quarto installs.
find_pandoc_dir <- function() {
  if (rmarkdown::pandoc_available("2.0")) return(dirname(rmarkdown::pandoc_exec()))
  cands <- c(Sys.getenv("RSTUDIO_PANDOC"),
             "C:/Program Files/RStudio/resources/app/bin/quarto/bin/tools",
             "C:/Program Files/RStudio/resources/app/bin/pandoc",
             "C:/Program Files/Quarto/bin/tools",
             file.path(Sys.getenv("LOCALAPPDATA"), "Pandoc"),
             file.path(Sys.getenv("LOCALAPPDATA"), "Programs", "Quarto", "bin", "tools"),
             "/Applications/RStudio.app/Contents/Resources/app/quarto/bin/tools",
             "/usr/lib/rstudio/resources/app/bin/quarto/bin/tools")
  for (d in cands[nzchar(cands)]) {
    exe <- file.path(d, if (.Platform$OS.type == "windows") "pandoc.exe" else "pandoc")
    if (file.exists(exe)) {
      Sys.setenv(RSTUDIO_PANDOC = d)
      rmarkdown::find_pandoc(cache = FALSE, dir = d)
      if (rmarkdown::pandoc_available("2.0")) return(d)
    }
  }
  NULL
}

report_path <- NA_character_
if (make_report) {
  section("HTML report", {
    pd <- find_pandoc_dir()
    if (is.null(pd)) {
      message("NOTE: pandoc was not found, so report.html was NOT rendered. All figures and tables ",
              "are in ", out_dir, ". Install pandoc (or RStudio/Quarto, which bundle it) or set ",
              "RSTUDIO_PANDOC to the folder containing pandoc.exe, then re-run.")
    } else {
      message("  pandoc: ", pd, " (", as.character(rmarkdown::pandoc_version()), ")")
      tmp <- file.path(tempdir(), paste0("ma685_report_", run$run_id))
      dir.create(tmp, showWarnings = FALSE, recursive = TRUE)
      report_path <- rmarkdown::render(
        file.path(.analysis_dir, "report.Rmd"), output_dir = out_dir, output_file = "report.html",
        intermediates_dir = tmp, knit_root_dir = tmp, envir = new.env(), quiet = TRUE,
        params = list(run_id = run$run_id, out_dir = normalizePath(out_dir, winslash = "/"),
                      analysis_dir = .analysis_dir)
      )
      message("  report: ", report_path)
    }
  })
}

message(sprintf("\nDone in %.1f min. Output: %s (%d figures).",
                as.numeric(difftime(Sys.time(), t_start, units = "mins")), out_dir, length(figures)))
if (length(failures)) {
  message("Sections that FAILED:\n  ", paste(failures, collapse = "\n  "))
  quit(status = 1)
}
