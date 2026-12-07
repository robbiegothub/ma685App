# make_fake_run.R -- write a FAKE run folder (runs/fake-r-test/) that follows docs/run_outputs.md,
# so the R pipeline can be developed and tested before real Python output exists.
#
# Everything here is simulated from a seed: no real or synthetic-patient data is read.
# Predictions come from made-up "models" (noisy versions of a known true risk model, Platt-scaled
# on the oof split), so the four models have different but plausible discrimination/calibration,
# there is drift on test_temporal, repeat visits per patient, and a few tiny subgroups that must
# be suppressed.
#
# Usage (from the repo root):  Rscript analysis/make_fake_run.R [run_id] [--set-latest]
#   --set-latest  also write runs/latest.txt (off by default so a real run's pointer is not clobbered)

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

args <- commandArgs(trailingOnly = TRUE)
set_latest <- "--set-latest" %in% args
args <- args[!grepl("^--", args)]
RUN_ID <- if (length(args)) args[1] else "fake-r-test"

suppressPackageStartupMessages(library(dplyr))
set.seed(685)

repo_root <- find_repo_root(.analysis_dir)
run_dir <- file.path(repo_root, "runs", RUN_ID)
dir.create(run_dir, recursive = TRUE, showWarnings = FALSE)

MODELS <- c("logreg", "rf", "lgbm", "ebm")
EVENTS_PER_SPLIT <- 2000

# ---- simulated patients and index events ------------------------------------------------------

make_patients <- function(n, prefix) {
  age <- round(pmin(97, pmax(18, rnorm(n, 58, 19))))
  data.frame(
    patient_id = sprintf("%s%06d", prefix, seq_len(n)),
    age0 = age,
    sex = sample(c("female", "male", "other", "unknown"), n, TRUE, c(.520, .475, .003, .002)),
    race = sample(c("white", "black", "asian", "other", "unknown"), n, TRUE, c(.62, .18, .07, .08, .05)),
    ethnicity = sample(c("hispanic", "not_hispanic", "unknown"), n, TRUE, c(.15, .80, .05)),
    insurance = ifelse(age >= 65 & runif(n) < 0.85, "medicare",
                       sample(c("medicaid", "private", "self_pay", "other", "unknown"), n, TRUE,
                              c(.30, .52, .09, .06, .03))),
    u = rnorm(n, 0, 0.5),  # unobserved patient frailty -> clustering of repeat visits
    stringsAsFactors = FALSE
  )
}

make_events <- function(patients, n_events, t0, t1) {
  visits <- 1 + rpois(nrow(patients), 0.45)
  idx <- rep(seq_len(nrow(patients)), visits)
  idx <- idx[seq_len(min(length(idx), n_events))]
  ev <- patients[idx, ]
  ev$index_time <- as.POSIXct(runif(nrow(ev), as.numeric(t0), as.numeric(t1)), origin = "1970-01-01",
                              tz = "UTC")
  ev$age <- pmin(99, ev$age0 + floor(runif(nrow(ev), 0, 2)))
  ev$age_band <- as.character(cut(ev$age, c(-Inf, 44, 64, 79, Inf), labels = AGE_BANDS))
  rownames(ev) <- NULL
  ev
}

# ---- task definitions: features, true coefficients, nonlinear terms -----------------------------

TASK_SPECS <- list(
  ed_admit_triage = list(
    prevalence = 0.30, enc_prefix = "ed_e", signal = 1.8,
    features = function(ev) {
      n <- nrow(ev)
      data.frame(
        age = ev$age,
        acuity = sample(1:5, n, TRUE, c(.05, .30, .45, .15, .05)),
        heart_rate = round(rnorm(n, 88, 18)),
        resp_rate = round(rnorm(n, 18, 4)),
        spo2 = round(pmin(100, rnorm(n, 96, 3))),
        temp_c = round(rnorm(n, 37, 0.7), 1),
        sbp = round(ifelse(runif(n) < 0.04, NaN, rnorm(n, 132, 22))),
        n_ed_visits_12m = rpois(n, 0.8),
        charlson = rpois(n, 1.5),
        cc_chest_pain = rbinom(n, 1, .15),
        cc_dyspnea = rbinom(n, 1, .10),
        cc_fall_injury = rbinom(n, 1, .08),
        cc_abdominal_pain = rbinom(n, 1, .12),
        sex_male = as.integer(ev$sex == "male")
      )
    },
    beta = c(age = 0.025, acuity = -0.6, heart_rate = 0.012, resp_rate = 0.06, spo2 = -0.08,
             temp_c = 0.2, sbp = -0.006, n_ed_visits_12m = 0.12, charlson = 0.25,
             cc_chest_pain = 0.4, cc_dyspnea = 0.6, cc_fall_injury = 0.2, cc_abdominal_pain = 0.1,
             sex_male = 0.1),
    nonlinear = function(X) cbind(spo2 = 0.9 * (X$spo2 < 92), age = 0.0004 * (X$age - 58)^2),
    subgroup_effect = function(ev) 0.15 * (ev$insurance == "medicaid")
  ),
  readmit30_discharge = list(
    prevalence = 0.13, enc_prefix = "ip_e", signal = 1.7,
    features = function(ev) {
      n <- nrow(ev)
      lab <- function(mu, s, p_miss) ifelse(runif(n) < p_miss, NaN, round(rnorm(n, mu, s), 1))
      data.frame(
        age = ev$age,
        los_days = round(rgamma(n, 2, scale = 2.5), 1),
        n_admits_12m = rpois(n, 0.7),
        charlson = rpois(n, 2),
        n_meds = rpois(n, 8),
        hemoglobin = lab(12, 1.8, 0.10),
        sodium = lab(138, 4, 0.08),
        albumin = lab(3.5, 0.5, 0.25),
        discharge_snf = rbinom(n, 1, 0.15),
        insurance_medicaid = as.integer(ev$insurance == "medicaid"),
        sex_male = as.integer(ev$sex == "male")
      )
    },
    beta = c(age = 0.012, los_days = 0.06, n_admits_12m = 0.35, charlson = 0.18, n_meds = 0.03,
             hemoglobin = -0.1, sodium = -0.03, albumin = -0.4, discharge_snf = 0.4,
             insurance_medicaid = 0.3, sex_male = 0.05),
    nonlinear = function(X) cbind(los_days = 0.5 * (X$los_days > 10)),
    subgroup_effect = function(ev) 0.2 * (ev$race == "black") - 0.1 * (ev$age_band == "80+")
  )
)

# Per-model "learned" approximations of the truth.
MODEL_SPECS <- list(
  logreg = list(shrink = 0.90, nl = 0.0, noise = 0.30, jitter = 0.05),
  rf     = list(shrink = 0.80, nl = 0.8, noise = 0.40, jitter = 0.15),
  lgbm   = list(shrink = 0.95, nl = 1.0, noise = 0.25, jitter = 0.10),
  ebm    = list(shrink = 0.92, nl = 0.9, noise = 0.28, jitter = 0.08)
)

centered <- function(X, mu) {
  Xc <- sweep(as.matrix(X), 2, mu[colnames(X)])
  Xc[is.na(Xc)] <- 0  # missing -> mean imputation
  Xc
}
nl_centered <- function(spec, X, nl_mu) {
  nl <- spec$nonlinear(X)
  nl[is.na(nl)] <- 0
  sweep(nl, 2, nl_mu[colnames(nl)])
}
# per-feature contributions (log-odds) of one model
contributions <- function(spec, mod, X, mu, nl_mu) {
  C <- sweep(centered(X, mu), 2, mod$beta[colnames(X)], `*`)
  nl <- nl_centered(spec, X, nl_mu) * mod$nl
  for (f in colnames(nl)) C[, f] <- C[, f] + nl[, f]
  C
}
score_of <- function(spec, mod, X, mu, nl_mu, noise) {
  mod$b0 + rowSums(contributions(spec, mod, X, mu, nl_mu)) + noise
}

all_preds <- list(); all_shap <- list(); all_gi <- list(); all_pdp <- list(); thresholds <- list()
params <- list(); n_index <- list(); prev_out <- list()

for (task in names(TASK_SPECS)) {
  spec <- TASK_SPECS[[task]]
  spec$beta <- spec$beta * spec$signal
  message("simulating ", task)
  pools <- list(
    oof = make_patients(1450, paste0(substr(task, 1, 2), "tr")),
    test_random = make_patients(1450, paste0(substr(task, 1, 2), "te")),
    test_temporal = make_patients(1450, paste0(substr(task, 1, 2), "tt"))
  )
  windows <- list(
    oof = as.POSIXct(c("2019-01-01", "2022-12-31"), tz = "UTC"),
    test_random = as.POSIXct(c("2019-01-01", "2022-12-31"), tz = "UTC"),
    test_temporal = as.POSIXct(c("2023-01-01", "2023-12-31"), tz = "UTC")
  )
  ev <- bind_rows(lapply(names(pools), function(s) {
    e <- make_events(pools[[s]], EVENTS_PER_SPLIT, windows[[s]][1], windows[[s]][2])
    e$split <- s
    e
  }))
  ev$encounter_id <- sprintf("%s%07d", spec$enc_prefix, sample.int(9e6, nrow(ev)))
  X <- spec$features(ev)
  is_oof <- ev$split == "oof"
  mu <- colMeans(X[is_oof, ], na.rm = TRUE)
  nl_mu <- colMeans(spec$nonlinear(X[is_oof, ]), na.rm = TRUE)
  truth <- list(beta = spec$beta, nl = 1, b0 = 0)
  lp <- score_of(spec, truth, X, mu, nl_mu, noise = 0) + ev$u + spec$subgroup_effect(ev)
  drift <- ifelse(ev$split == "test_temporal", 0.35 + 0.15 * scale(X$age)[, 1], 0)
  b0 <- uniroot(function(b) mean(plogis(b + lp[is_oof])) - spec$prevalence, c(-10, 10))$root
  ev$y_true <- rbinom(nrow(ev), 1, plogis(b0 + lp + drift))
  ev$fold <- ifelse(is_oof, as.integer(factor(ev$patient_id)) %% 5L, -1L)
  n_index[[task]] <- nrow(ev)
  prev_out[[task]] <- mean(ev$y_true)

  test_rows <- which(ev$split == "test_random")
  shap_rows <- sample(test_rows, min(1000, length(test_rows)))
  pdp_rows <- sample(test_rows, min(500, length(test_rows)))
  thresholds[[task]] <- list()
  params[[task]] <- list()

  for (m in MODELS) {
    ms <- MODEL_SPECS[[m]]
    mod <- list(beta = spec$beta * ms$shrink * exp(rnorm(length(spec$beta), 0, ms$jitter)),
                nl = ms$nl, b0 = 0)
    names(mod$beta) <- names(spec$beta)
    noise <- rnorm(nrow(ev), 0, ms$noise)
    score <- score_of(spec, mod, X, mu, nl_mu, noise)
    platt <- coef(glm(ev$y_true[is_oof] ~ score[is_oof], family = binomial()))
    to_prob <- function(s) plogis(platt[1] + platt[2] * s)
    p <- to_prob(score)

    all_preds[[length(all_preds) + 1]] <- data.frame(
      task = task, model = m, split = ev$split, fold = as.integer(ev$fold),
      patient_id = ev$patient_id, encounter_id = ev$encounter_id, index_time = ev$index_time,
      y_true = as.integer(ev$y_true), y_prob = p,
      sex = ev$sex, race = ev$race, ethnicity = ev$ethnicity, insurance = ev$insurance,
      age_band = ev$age_band, stringsAsFactors = FALSE
    )
    thr <- unname(quantile(p[is_oof & ev$y_true == 1], 0.20))
    thresholds[[task]][[m]] <- list(threshold = round(thr, 4), policy = "sensitivity>=0.80",
                                    chosen_on = "oof")
    params[[task]][[m]] <- list(
      search_space = switch(m, logreg = list(C = c(0.01, 0.1, 1, 10)),
                            rf = list(n_estimators = c(300, 600), max_depth = c(6, 10, NA)),
                            lgbm = list(learning_rate = c(0.03, 0.1), num_leaves = c(15, 31, 63)),
                            ebm = list(interactions = c(0, 10), max_bins = c(64, 256))),
      best_params = switch(m, logreg = list(C = 0.1), rf = list(n_estimators = 600, max_depth = 10),
                           lgbm = list(learning_rate = 0.03, num_leaves = 31),
                           ebm = list(interactions = 10, max_bins = 256)),
      inner_cv = list(folds = 3, scoring = "roc_auc"), outer_cv_folds = 5L
    )

    # Local contributions on <= 1000 test_random rows, explaining the uncalibrated output.
    # logreg/lgbm/ebm: log-odds. rf: probability scale (TreeSHAP on predict_proba), mimicked here
    # by multiplying log-odds contributions by p(1 - p) at the base rate.
    Xs <- X[shap_rows, ]
    C <- contributions(spec, mod, Xs, mu, nl_mu)
    Fv <- as.matrix(Xs)
    if (m == "rf") C <- C * spec$prevalence * (1 - spec$prevalence)
    if (m == "ebm") {
      # one pairwise interaction term "a & b" (feature_value is NaN for interactions)
      pair <- names(sort(-abs(mod$beta)))[1:2]
      inter <- 0.15 * centered(Xs[pair[1]], mu)[, 1] * centered(Xs[pair[2]], mu)[, 1] /
        (sd(Xs[[pair[1]]], na.rm = TRUE) * sd(Xs[[pair[2]]], na.rm = TRUE))
      C <- cbind(C, inter - mean(inter))
      colnames(C)[ncol(C)] <- paste(pair, collapse = " & ")
      Fv <- cbind(Fv, NaN)
    }
    all_shap[[length(all_shap) + 1]] <- data.frame(
      task = task, model = m, encounter_id = rep(ev$encounter_id[shap_rows], ncol(C)),
      feature = rep(colnames(C), each = nrow(C)), contribution = as.vector(C),
      feature_value = as.numeric(as.vector(Fv)),
      scale = if (m == "rf") "probability" else "logodds", stringsAsFactors = FALSE
    )

    # global importance
    perm <- t(sapply(names(spec$beta), function(f) {
      base <- auroc_fast(ev$y_true[test_rows], score[test_rows])
      drops <- replicate(5, {
        Xp <- X[test_rows, ]
        Xp[[f]] <- sample(Xp[[f]])
        base - auroc_fast(ev$y_true[test_rows],
                          score_of(spec, mod, Xp, mu, nl_mu, noise[test_rows]))
      })
      c(mean(drops), sd(drops))
    }))
    gi <- data.frame(task = task, model = m, method = "permutation", feature = rownames(perm),
                     importance = perm[, 1], importance_sd = perm[, 2])
    mean_abs <- colMeans(abs(C))
    gi_add <- function(method, imp) data.frame(task = task, model = m, method = method,
                                               feature = names(imp), importance = unname(imp),
                                               importance_sd = NA_real_)
    sds <- apply(X[is_oof, ], 2, sd, na.rm = TRUE)
    std_beta <- abs(mod$beta * sds[names(mod$beta)])
    gi <- rbind(gi, switch(m,
      logreg = gi_add("coef", mod$beta * sds[names(mod$beta)]),            # signed
      rf     = gi_add("impurity", std_beta^0.8 / sum(std_beta^0.8) * runif(1, 0.9, 1.1)),
      lgbm   = gi_add("gain", std_beta^1.2 / sum(std_beta^1.2)),             # sums to 1
      ebm    = gi_add("ebm_term", mean_abs)                                  # incl. interaction
    ), gi_add("mean_abs_contribution", mean_abs))
    rownames(gi) <- NULL
    all_gi[[length(all_gi) + 1]] <- gi

    # PDP: top <= 8 numeric (non-binary) features by permutation importance, 20-point grid
    numeric_feats <- names(spec$beta)[vapply(X[names(spec$beta)], function(v)
      length(unique(na.omit(v))) > 2, logical(1))]
    top <- head(numeric_feats[order(-perm[numeric_feats, 1])], 8)
    for (f in top) {
      grid <- seq(quantile(X[[f]], 0.05, na.rm = TRUE), quantile(X[[f]], 0.95, na.rm = TRUE),
                  length.out = 20)
      mp <- vapply(grid, function(g) {
        Xg <- X[pdp_rows, ]
        Xg[[f]] <- g
        mean(to_prob(score_of(spec, mod, Xg, mu, nl_mu, noise[pdp_rows])))
      }, numeric(1))
      all_pdp[[length(all_pdp) + 1]] <- data.frame(task = task, model = m, feature = f,
                                                   grid_value = grid, mean_prob = mp)
    }
  }
}

preds <- bind_rows(all_preds)
shap <- bind_rows(all_shap)
gi <- bind_rows(all_gi)
pdp <- bind_rows(all_pdp)

# Python-style point metrics
thr_tab <- thresholds_table(thresholds)
metrics <- preds %>%
  left_join(thr_tab[c("task", "model", "threshold")], by = c("task", "model")) %>%
  group_by(task, model, split) %>%
  group_modify(function(g, k) {
    tm <- threshold_metrics(g$y_true, g$y_prob, g$threshold[1])
    v <- c(auroc = auroc_fast(g$y_true, g$y_prob), auprc = auprc_ap(g$y_true, g$y_prob),
           brier = brier_score(g$y_true, g$y_prob), tm, threshold = g$threshold[1], n = nrow(g),
           prevalence = mean(g$y_true))
    data.frame(metric = names(v), value = unname(v))
  }) %>%
  ungroup() %>%
  as.data.frame()

manifest <- list(
  run_id = RUN_ID,
  created_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
  data_source = "FAKE: simulated by analysis/make_fake_run.R (not patient data, not the synthetic generator)",
  git_commit = "fake",
  python_version = "n/a (fake run written by R)",
  tasks = names(TASK_SPECS),
  models = MODELS,
  n_index_events = n_index,
  prevalence = lapply(prev_out, function(x) round(x, 4)),
  temporal_cutoff = "2023-01-01"
)
quality <- list(
  patients = list(invalid_vocab = 3L, duplicate_patient_id = 0L, birth_after_death = 1L),
  encounters = list(end_before_start = 7L, missing_triage_time = 41L, orphan_encounter = 2L),
  labs = list(implausible_value = 18L, unit_mismatch = 5L),
  rows_in = list(patients = 4350L * 2L, encounters = 21000L, labs = 160000L),
  rows_quarantined = list(patients = 4L, encounters = 50L, labs = 23L)
)

write_json <- function(x, file) jsonlite::write_json(x, file.path(run_dir, file), auto_unbox = TRUE,
                                                     pretty = TRUE, digits = NA, na = "null")
write_json(manifest, "manifest.json")
write_json(thresholds, "thresholds.json")
write_json(params, "params.json")
write_json(quality, "quality_report.json")
arrow::write_parquet(preds, file.path(run_dir, "predictions.parquet"))
arrow::write_parquet(metrics, file.path(run_dir, "metrics.parquet"))
arrow::write_parquet(gi, file.path(run_dir, "global_importance.parquet"))
arrow::write_parquet(shap, file.path(run_dir, "shap.parquet"))
arrow::write_parquet(pdp, file.path(run_dir, "pdp.parquet"))
if (set_latest) writeLines(RUN_ID, file.path(repo_root, "runs", "latest.txt"))

message(sprintf("Wrote fake run to %s: %d prediction rows, %d shap rows, %d pdp rows.",
                run_dir, nrow(preds), nrow(shap), nrow(pdp)))
