# theme.R -- one ggplot look for every figure, and one fixed model -> colour mapping.
# Every colour used in figures comes from the wesanderson package.

MODEL_LEVELS <- c("logreg", "rf", "lgbm", "ebm")

# Fixed model colours (picked from Darjeeling1/Darjeeling2 so they stay distinct).
MODEL_COLORS <- c(
  logreg = wesanderson::wes_palette("Darjeeling2")[2],  # dark blue  (#046C9A), the baseline
  rf     = wesanderson::wes_palette("Darjeeling1")[2],  # teal green (#00A08A)
  lgbm   = wesanderson::wes_palette("Darjeeling1")[4],  # orange     (#F98400)
  ebm    = wesanderson::wes_palette("Darjeeling1")[1]   # red        (#FF0000)
)
MODEL_COLORS <- vapply(MODEL_COLORS, as.character, character(1))

# Neutral colours for reference lines ("treat all/none", diagonals, missing values).
NEUTRAL_DARK  <- as.character(wesanderson::wes_palette("IsleofDogs1")[4])  # near-black #0F0D0E
NEUTRAL_GREY  <- as.character(wesanderson::wes_palette("IsleofDogs1")[6])  # grey       #8D8680
NEUTRAL_LIGHT <- as.character(wesanderson::wes_palette("IsleofDogs1")[5])  # light grey #D9D0D3

# dx_check agreement levels (badge colours in figures; the text label is always shown too).
AGREEMENT_COLORS <- c(
  well_supported     = as.character(wesanderson::wes_palette("Darjeeling1")[2]),  # teal green #00A08A
  uncertain          = as.character(wesanderson::wes_palette("Darjeeling1")[3]),  # amber      #F2AD00
  not_well_supported = as.character(wesanderson::wes_palette("FantasticFox1")[5]) # dark red   #B40F20
)
AGREEMENT_LABELS <- c(well_supported = "Well supported", uncertain = "Uncertain",
                      not_well_supported = "Not well supported")
agreement_palette <- function() stats::setNames(AGREEMENT_COLORS, AGREEMENT_LABELS[names(AGREEMENT_COLORS)])

# Clean-vs-messy grid cells (train variant -> test variant).
GRID_COLORS <- c(
  "train clean, test clean" = as.character(wesanderson::wes_palette("FantasticFox1")[3]),  # #46ACC8
  "train messy, test messy" = as.character(wesanderson::wes_palette("FantasticFox1")[5]),  # #B40F20
  "train clean, test messy" = as.character(wesanderson::wes_palette("FantasticFox1")[1])   # #DD8D29
)
grid_palette <- function() GRID_COLORS

# Sequential fill for heatmaps (light grey-blue -> dark blue).
HEAT_LOW  <- as.character(wesanderson::wes_palette("Chevalier1")[3])   # #D3DDDC
HEAT_HIGH <- as.character(wesanderson::wes_palette("Darjeeling2")[2])  # #046C9A

# Continuous palette for SHAP beeswarm feature values (low -> high).
zissou_continuous <- function(n = 100) {
  as.character(wesanderson::wes_palette("Zissou1", n, type = "continuous"))
}

# n distinct discrete colours (subgroup levels etc.) built only from wesanderson palettes.
wes_discrete <- function(n) {
  pool <- unique(c(
    as.character(wesanderson::wes_palette("Darjeeling1")),
    as.character(wesanderson::wes_palette("Darjeeling2"))[c(2, 4, 1)],
    as.character(wesanderson::wes_palette("FantasticFox1")),
    as.character(wesanderson::wes_palette("Moonrise3"))
  ))
  if (n > length(pool)) {
    pool <- as.character(wesanderson::wes_palette("Zissou1", n, type = "continuous"))
  }
  pool[seq_len(n)]
}

# Models present in the data, in the canonical order (unknown models appended).
model_levels <- function(models) {
  models <- unique(as.character(models))
  c(intersect(MODEL_LEVELS, models), sort(setdiff(models, MODEL_LEVELS)))
}

model_palette <- function(models = MODEL_LEVELS) {
  lv <- model_levels(models)
  extra <- setdiff(lv, names(MODEL_COLORS))
  cols <- MODEL_COLORS
  if (length(extra)) {
    cols <- c(cols, stats::setNames(rev(wes_discrete(length(extra) + 6))[seq_along(extra)], extra))
  }
  cols[lv]
}

scale_color_model <- function(models = MODEL_LEVELS, ...) {
  ggplot2::scale_color_manual(values = model_palette(models), name = "Model", ...)
}
scale_fill_model <- function(models = MODEL_LEVELS, ...) {
  ggplot2::scale_fill_manual(values = model_palette(models), name = "Model", ...)
}

theme_ma685 <- function(base_size = 10) {
  ggplot2::theme_minimal(base_size = base_size) +
    ggplot2::theme(
      panel.grid.minor = ggplot2::element_blank(),
      panel.border = ggplot2::element_rect(fill = NA, colour = NEUTRAL_LIGHT),
      strip.text = ggplot2::element_text(face = "bold"),
      strip.background = ggplot2::element_rect(fill = "white", colour = NA),
      legend.position = "bottom",
      plot.title = ggplot2::element_text(face = "bold"),
      plot.caption = ggplot2::element_text(colour = NEUTRAL_GREY, hjust = 0),
      plot.background = ggplot2::element_rect(fill = "white", colour = NA)
    )
}

TASK_LABELS <- c(
  dx_check = "Diagnosis check (does the chart support the initial diagnosis?)",
  ed_admit_triage = "ED admission (at triage)",
  readmit30_discharge = "30-day readmission (at discharge)"
)
# Readable task name (character), e.g. for titles.
task_label <- function(x) {
  x <- as.character(x)
  out <- unname(TASK_LABELS[x])
  ifelse(is.na(out), x, out)
}
# Same, as a factor in the canonical task order, for facet columns (so facets do not sort
# alphabetically by label).
task_factor <- function(x) {
  out <- task_label(x)
  factor(out, levels = unique(c(unname(TASK_LABELS), sort(unique(out)))))
}

# Save a figure as a 300-dpi PNG and return the path (invisibly).
save_fig <- function(plot, path, width = 8, height = 5, dpi = 300) {
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  ggplot2::ggsave(path, plot, width = width, height = height, dpi = dpi, bg = "white")
  invisible(path)
}
