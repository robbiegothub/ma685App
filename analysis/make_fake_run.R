# make_fake_run.R -- write a FAKE run folder (runs/fake-r-test/) that follows docs/run_outputs.md,
# so the R pipeline can be developed and tested before real Python output exists.
#
# Everything here is simulated from a seed: no real or synthetic-patient data is read.
# Predictions come from made-up "models" (noisy versions of a known true risk model, Platt-scaled
# on the oof split), so the four models have different but plausible discrimination/calibration,
# there is drift on test_temporal, repeat visits per patient, and a few tiny subgroups that must
# be suppressed.
# v2: also the primary multi-class task dx_check (10 target groups + other), clean and messy data
# variants, class_probs.parquet, decision_support.json, clean_vs_messy.parquet and
# normalization_report.json (see the dx_check block below and docs/run_outputs.md "v2 additions").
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
metrics$data_variant <- "clean"
metrics$train_variant <- "clean"
preds$data_variant <- "clean"

# ==== dx_check (round 2, primary, multi-class) =====================================================
# Simulated "chart picture": each event has a dominant group and a clarity; the Bayes posterior Q
# over the 11 classes is a softmax of that picture and the confirmed final group is DRAWN from Q,
# so Q is perfectly calibrated. Models see a shrunken, noisy version of log Q (more noise on the
# messy variant and on test_temporal) and are calibrated on oof by vector scaling (temperature +
# per-class bias). The RN's initial diagnosis is correct more often when the chart is clear, and
# when wrong it is a plausible alternative (posterior-weighted or a confusable group), so
# support_prob = P(proposed) is informative but not perfect.

DX_TASK <- "dx_check"
DX_CLASSES <- c("pneumonia", "heart_failure", "copd_asthma", "pulmonary_embolism", "acs", "sepsis",
                "uti", "aki", "gi_bleed", "dka", "other")        # first 10 pool groups + other
DX_PRIOR <- c(.13, .11, .09, .05, .08, .09, .08, .05, .05, .04, .23)
DX_PRIOR <- DX_PRIOR / sum(DX_PRIOR)
DX_CONFUSABLE <- list(
  pneumonia = c("heart_failure", "copd_asthma", "pulmonary_embolism", "sepsis"),
  heart_failure = c("copd_asthma", "pneumonia", "acs"), copd_asthma = c("heart_failure", "pneumonia"),
  pulmonary_embolism = c("pneumonia", "acs"), acs = c("pulmonary_embolism", "heart_failure"),
  sepsis = c("uti", "pneumonia"), uti = "sepsis", aki = c("dka", "sepsis"), gi_bleed = "other",
  dka = c("aki", "sepsis"), other = c("sepsis", "gi_bleed"))
DX_MODEL_SPECS <- list(   # shrink of log Q, model noise sd
  logreg = list(shrink = 0.80, noise = 0.45), rf = list(shrink = 0.85, noise = 0.40),
  lgbm = list(shrink = 0.92, noise = 0.33), ebm = list(shrink = 0.90, noise = 0.36))
DX_MESSY_NOISE <- 0.50        # extra input noise on messy data
DX_MESSY_ADAPT <- 0.75        # a model trained on messy data absorbs part of it
DX_TEMPORAL_NOISE <- 0.30
DEFAULT_DX_MODEL <- "lgbm"
K <- length(DX_CLASSES)

softmax_rows <- function(S) {
  S <- S - apply(S, 1, max)
  E <- exp(S)
  E / rowSums(E)
}
draw_rows <- function(W) {  # one categorical draw per row of a (non-negative) weight matrix
  CQ <- (W / rowSums(W)) %*% upper.tri(diag(ncol(W)), diag = TRUE)
  pmin(ncol(W), 1L + as.integer(rowSums(CQ < runif(nrow(W)))))
}
# Vector scaling: P = softmax(T * Z + b), T and b (b[K] = 0) fitted by minimum log loss on oof.
fit_vector_scaling <- function(Z, y) {
  n <- nrow(Z)
  Y <- diag(ncol(Z))[y, ]
  f <- function(th) {
    P <- softmax_rows(th[1] * Z + matrix(c(th[-1], 0), n, ncol(Z), byrow = TRUE))
    -mean(log(pmax(P[cbind(seq_len(n), y)], 1e-15)))
  }
  g <- function(th) {
    P <- softmax_rows(th[1] * Z + matrix(c(th[-1], 0), n, ncol(Z), byrow = TRUE))
    G <- (P - Y) / n
    c(sum(G * Z), colSums(G)[-ncol(Z)])
  }
  optim(c(1, rep(0, ncol(Z) - 1)), f, g, method = "BFGS")$par
}
apply_vector_scaling <- function(Z, th) {
  softmax_rows(th[1] * Z + matrix(c(th[-1], 0), nrow(Z), ncol(Z), byrow = TRUE))
}

message("simulating ", DX_TASK)
dx_pools <- list(oof = make_patients(1450, "dxtr"), test_random = make_patients(1450, "dxte"),
                 test_temporal = make_patients(1450, "dxtt"))
dx_windows <- list(oof = as.POSIXct(c("2019-01-01", "2022-12-31"), tz = "UTC"),
                   test_random = as.POSIXct(c("2019-01-01", "2022-12-31"), tz = "UTC"),
                   test_temporal = as.POSIXct(c("2023-01-01", "2023-12-31"), tz = "UTC"))
dev <- bind_rows(lapply(names(dx_pools), function(s) {
  e <- make_events(dx_pools[[s]], EVENTS_PER_SPLIT, dx_windows[[s]][1], dx_windows[[s]][2])
  e$split <- s
  e
}))
n_dx <- nrow(dev)
dev$encounter_id <- sprintf("dx_e%07d", sample.int(9e6, n_dx))
dev$fold <- ifelse(dev$split == "oof", as.integer(factor(dev$patient_id)) %% 5L, -1L)
is_oof_dx <- dev$split == "oof"

Cmat <- matrix(0, K, K, dimnames = list(DX_CLASSES, DX_CLASSES))
for (k in DX_CLASSES) Cmat[k, DX_CONFUSABLE[[k]]] <- 1
dom <- sample.int(K, n_dx, TRUE, DX_PRIOR)
clarity <- pmax(0, rnorm(n_dx, 3.6, 1) - 0.6 * (dev$age_band == "80+") + 0.4 * dev$u)
S <- matrix(log(DX_PRIOR), n_dx, K, byrow = TRUE)
S[cbind(seq_len(n_dx), dom)] <- S[cbind(seq_len(n_dx), dom)] + clarity
S <- S + clarity * Cmat[dom, ] * matrix(runif(n_dx * K, 0.3, 0.7), n_dx)
S <- S + matrix(rnorm(n_dx * K, 0, 0.6), n_dx)
Q <- softmax_rows(S)
y_dx <- draw_rows(Q)

# RN's initial (proposed) diagnosis
q_true <- Q[cbind(seq_len(n_dx), y_dx)]
p_correct <- plogis(4 + 1.6 * qlogis(pmin(pmax(q_true, 1e-4), 1 - 1e-4)))
init_correct <- rbinom(n_dx, 1, p_correct)
Q0 <- Q
Q0[cbind(seq_len(n_dx), y_dx)] <- 0
Q0[, K] <- 0.5 * Q0[, K]
alt_post <- draw_rows(Q0)
Cr <- Cmat[y_dx, ]
Cr[Cr == 0] <- 0.05
Cr[cbind(seq_len(n_dx), y_dx)] <- 0
alt_conf <- draw_rows(Cr)
proposed_idx <- ifelse(init_correct == 1, y_dx, ifelse(runif(n_dx) < 0.5, alt_post, alt_conf))
# a non-target initial diagnosis (group "other") is out of scope for the tool
proposed_class <- ifelse(proposed_idx == K, OUT_OF_SCOPE, DX_CLASSES[proposed_idx])
true_class <- DX_CLASSES[y_dx]

completeness <- list(clean = round(rbeta(n_dx, 9, 2), 3))
completeness$messy <- round(pmax(0, completeness$clean - rbeta(n_dx, 2, 7)), 3)

messy_noise <- matrix(rnorm(n_dx * K, 0, DX_MESSY_NOISE), n_dx)
temporal_noise <- matrix(rnorm(n_dx * K, 0, DX_TEMPORAL_NOISE), n_dx) * (dev$split == "test_temporal")
logQ <- log(Q)

support_of <- function(P) {
  s <- rep(NA_real_, n_dx)
  ins <- proposed_class != OUT_OF_SCOPE
  s[ins] <- P[cbind(which(ins), match(proposed_class[ins], DX_CLASSES))]
  s
}
derive_thresholds <- function(support, correct, max_alert = 0.10, min_prec = 0.90) {
  ok <- !is.na(support)
  s <- support[ok]
  y <- correct[ok]
  unc <- unname(quantile(s[y == 1], max_alert, type = 1))
  grid <- seq(round(unc + 0.01, 3), 0.99, by = 0.005)
  prec <- vapply(grid, function(t) if (sum(s >= t) >= 50) mean(y[s >= t]) else NA_real_, numeric(1))
  well <- grid[which(!is.na(prec) & prec >= min_prec)[1]]
  if (is.na(well)) well <- 0.95
  c(well_supported = round(well, 3), uncertain = round(unc, 3))
}
levels_of <- function(support, th, compl, warn_below = 0.6) {
  lvl <- level_from_thresholds(support, th[["well_supported"]], th[["uncertain"]])
  # incomplete chart -> one step toward "uncertain"
  low <- !is.na(lvl) & compl < warn_below
  lvl[low] <- "uncertain"
  lvl
}
top3_of <- function(P) {
  o <- t(apply(P, 1, function(r) order(r, decreasing = TRUE)[1:3]))
  paste(DX_CLASSES[o[, 1]], DX_CLASSES[o[, 2]], DX_CLASSES[o[, 3]], sep = ";")
}

dx_probs <- list()      # model|variant -> P (all splits)
dx_thresholds <- list()
cm_probs <- list()      # clean-trained model on messy inputs (only for the clean_vs_messy grid)
for (m in MODELS) {
  ms <- DX_MODEL_SPECS[[m]]
  base <- ms$shrink * logQ + matrix(rnorm(n_dx * K, 0, ms$noise), n_dx) + temporal_noise
  Z <- list(clean = base, messy = base + DX_MESSY_ADAPT * messy_noise)
  th_clean <- NULL
  for (v in names(Z)) {
    cal <- fit_vector_scaling(Z[[v]][is_oof_dx, ], y_dx[is_oof_dx])
    dx_probs[[paste(m, v, sep = "|")]] <- apply_vector_scaling(Z[[v]], cal)
    if (v == "clean") {
      th_clean <- cal
      dx_thresholds[[m]] <- derive_thresholds(support_of(dx_probs[[paste(m, v, sep = "|")]])[is_oof_dx],
                                              init_correct[is_oof_dx])
    }
  }
  # train clean, test messy: clean model and calibration, messy inputs (not adapted)
  cm_probs[[m]] <- apply_vector_scaling(base + messy_noise, th_clean)
}

# Messy extracts carry raw site identifiers: different patient_id / encounter_id strings for the same
# people and visits. split_key is the clean patient_id (mapped through the synthetic truth key) and
# is what pairs the variants.
messy_pid_map <- setNames(sprintf("SITE-%08d", sample.int(9e7, length(unique(dev$patient_id)))),
                          unique(dev$patient_id))
ids <- list(clean = list(patient_id = dev$patient_id, encounter_id = dev$encounter_id),
            messy = list(patient_id = unname(messy_pid_map[dev$patient_id]),
                         encounter_id = sprintf("V%09d", sample.int(9e8, n_dx))))

dx_pred_rows <- list()
dx_cp_rows <- list()
dx_metric_rows <- list()
cvm_rows <- list()
dx_cell_metrics <- function(P, rows, support, level) {
  dx_core_metrics(y_dx[rows], P[rows, , drop = FALSE], support[rows], init_correct[rows], level[rows])
}
# cells: train -> test variant. clean->messy (clean model and calibration on messy inputs) is only
# scored on the test splits.
dx_grid <- list(c("clean", "clean"), c("messy", "messy"), c("clean", "messy"))
for (m in MODELS) for (g in dx_grid) {
  tv <- g[1]
  v <- g[2]
  P <- if (tv == v) dx_probs[[paste(m, v, sep = "|")]] else cm_probs[[m]]
  rows_out <- if (tv == v) seq_len(n_dx) else which(dev$split != "oof")
  support <- support_of(P)
  level <- levels_of(support, dx_thresholds[[m]], completeness[[v]])
  r <- rows_out
  dx_pred_rows[[length(dx_pred_rows) + 1]] <- data.frame(
    task = DX_TASK, model = m, split = dev$split[r], fold = as.integer(dev$fold[r]),
    patient_id = ids[[v]]$patient_id[r], encounter_id = ids[[v]]$encounter_id[r],
    index_time = dev$index_time[r], y_true = NA_integer_, y_prob = NA_real_,
    sex = dev$sex[r], race = dev$race[r], ethnicity = dev$ethnicity[r], insurance = dev$insurance[r],
    age_band = dev$age_band[r],
    true_class = true_class[r], proposed_class = proposed_class[r],
    pred_class = DX_CLASSES[max.col(P[r, , drop = FALSE], ties.method = "first")], support_prob = support[r],
    initial_correct = as.integer(init_correct[r]), agreement_level = level[r],
    top3 = top3_of(P[r, , drop = FALSE]), completeness = completeness[[v]][r],
    data_variant = v, train_variant = tv, split_key = dev$patient_id[r], stringsAsFactors = FALSE)
  dx_cp_rows[[length(dx_cp_rows) + 1]] <- data.frame(
    task = DX_TASK, model = m, split = rep(dev$split[r], K), data_variant = v, train_variant = tv,
    encounter_id = rep(ids[[v]]$encounter_id[r], K), split_key = rep(dev$patient_id[r], K),
    class = rep(DX_CLASSES, each = length(r)), prob = as.vector(P[r, , drop = FALSE]),
    stringsAsFactors = FALSE)
  for (s in unique(dev$split[r])) {
    rows <- which(dev$split == s)
    val <- c(dx_cell_metrics(P, rows, support, level), n = length(rows), n_classes = K)
    dx_metric_rows[[length(dx_metric_rows) + 1]] <- data.frame(
      task = DX_TASK, model = m, split = s, metric = names(val), value = unname(val),
      data_variant = v, train_variant = tv, stringsAsFactors = FALSE)
    if (s != "oof") {
      cvm_rows[[length(cvm_rows) + 1]] <- data.frame(task = DX_TASK, model = m, train_variant = tv,
                                                     test_variant = v, split = s, metric = names(val),
                                                     value = unname(val), stringsAsFactors = FALSE)
    }
  }
}

preds <- bind_rows(preds, bind_rows(dx_pred_rows))
metrics <- bind_rows(metrics, bind_rows(dx_metric_rows))
class_probs <- bind_rows(dx_cp_rows)
clean_vs_messy <- bind_rows(cvm_rows)
n_index[[DX_TASK]] <- n_dx

decision_support <- c(
  as.list(dx_thresholds[[DEFAULT_DX_MODEL]]),
  list(derived_on = "oof", model = DEFAULT_DX_MODEL, data_variant = "clean",
       policy = list(max_alert_rate_when_correct = 0.10, min_precision_well_supported = 0.90),
       completeness_warn_below = 0.6,
       per_model = lapply(dx_thresholds, as.list))
)

# normalization report of the (fake) messy load
norm_field <- function(n, a, r, prec) {
  auto <- round(n * a)
  review <- round(n * r)
  list(n = n, auto = auto, review = review, unmapped = n - auto - review, auto_precision = prec)
}
normalization_report <- list(
  source = "messy (FAKE)",
  fields = list(
    `diagnoses.dx_text` = norm_field(14200, 0.78, 0.14, 0.981),
    `encounters.chief_complaint` = norm_field(6000, 0.88, 0.08, 0.992),
    `labs.lab_code` = norm_field(160000, 0.95, 0.04, 0.998),
    `labs.unit` = norm_field(160000, 0.91, 0.06, 0.995),
    `medications.drug_name` = norm_field(42000, 0.82, 0.11, 0.986),
    `vitals.vital_code` = norm_field(98000, 0.97, 0.02, 0.999),
    `patients.race` = norm_field(4350, 0.96, 0.02, 0.997),
    `patients.insurance` = norm_field(4350, 0.93, 0.05, 0.994)
  ),
  unmapped_terms = list(
    list(field = "diagnoses.dx_text", term = "sob ?pna", count = 212L),
    list(field = "diagnoses.dx_text", term = "r/o acs", count = 168L),
    list(field = "diagnoses.dx_text", term = "chf exac vs copd", count = 97L),
    list(field = "medications.drug_name", term = "home meds per list", count = 84L),
    list(field = "diagnoses.dx_text", term = "uro sepsis?", count = 61L),
    list(field = "labs.unit", term = "mmol", count = 44L),
    list(field = "encounters.chief_complaint", term = "not feeling right", count = 39L),
    list(field = "diagnoses.dx_text", term = "gib vs coffee ground emesis", count = 23L),
    list(field = "diagnoses.dx_text", term = "rare free text", count = 4L)
  ),
  date_ambiguity = list(
    `encounters.start_time` = list(n_values = 21000L, ambiguous = 640L, resolved = 602L, unresolved = 38L),
    `labs.result_time` = list(n_values = 160000L, ambiguous = 2100L, resolved = 2040L, unresolved = 60L),
    `diagnoses.recorded_time` = list(n_values = 14200L, ambiguous = 410L, resolved = 371L, unresolved = 39L)
  ),
  accuracy = list(auto_precision = 0.991, review_rate = 0.052, unmapped_rate = 0.024,
                  column_map_accuracy = 0.958, n_truth_checked = 25000L)
)

manifest <- list(
  run_id = RUN_ID,
  created_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
  data_source = "FAKE: simulated by analysis/make_fake_run.R (not patient data, not the synthetic generator)",
  git_commit = "fake",
  python_version = "n/a (fake run written by R)",
  tasks = c(DX_TASK, names(TASK_SPECS)),
  models = MODELS,
  n_index_events = n_index,
  prevalence = lapply(prev_out, function(x) round(x, 4)),   # binary tasks only
  temporal_cutoff = "2023-01-01",
  dx_classes = DX_CLASSES,
  data_variants = c("clean", "messy"),
  split_key_source = "truth_key (FAKE: clean patient_id)"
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
arrow::write_parquet(class_probs, file.path(run_dir, "class_probs.parquet"))
arrow::write_parquet(clean_vs_messy, file.path(run_dir, "clean_vs_messy.parquet"))
write_json(decision_support, "decision_support.json")
write_json(normalization_report, "normalization_report.json")
if (set_latest) writeLines(RUN_ID, file.path(repo_root, "runs", "latest.txt"))

message(sprintf("Wrote fake run to %s: %d prediction rows (%d dx_check), %d class_probs rows, %d shap rows, %d pdp rows.",
                run_dir, nrow(preds), sum(preds$task == DX_TASK), nrow(class_probs), nrow(shap), nrow(pdp)))
dxs <- preds[preds$task == DX_TASK & preds$split == "test_random" & preds$model == MODELS[1] &
               preds$train_variant == "clean" & preds$data_variant == "clean", ]
for (g in dx_grid) {
  mm <- metrics[metrics$task == DX_TASK & metrics$split == "test_random" & metrics$train_variant == g[1] &
                  metrics$data_variant == g[2] & metrics$metric %in% c("top1_acc", "macro_auroc", "agreement_auroc"), ]
  message(sprintf("  dx_check test_random %s->%s: %s", g[1], g[2],
                  paste(sprintf("%s/%s=%.3f", mm$model, mm$metric, mm$value), collapse = " ")))
}
ins <- !is.na(dxs$support_prob)
message(sprintf("  dx_check: initial correct among in-scope %.3f, out-of-scope share %.3f",
                mean(dxs$initial_correct[ins]), mean(!ins)))
