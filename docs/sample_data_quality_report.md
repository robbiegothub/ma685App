# Sample data-quality report (synthetic messy extract)

> **Synthetic data only.** Every number here comes from the deliberately messy two-site extract that
> `python data/synthetic/generate.py --messy` writes to `data/synthetic/output_messy/` (seed 685, 5,000
> patients). No real patient data was used. Only aggregates are shown: no rows and no identifiers.
> The column map was **auto-confirmed** because this is synthetic data. Real data needs a column map a human has confirmed (`config/column_map.yaml`);
> the normalizer refuses to run without it.

How to reproduce it:

```
python -m ma685.normalize run data/synthetic/output_messy --out runs/norm_check --auto-confirm --truth data/synthetic/output_messy/truth
```

The run writes:

- `provenance.parquet`: one row per normalization decision.
- `review_queue.csv`: the items a person must confirm.
- `normalization_report.json` and `.md`: the full version of this page.

Training runs write the same files under `runs/<run>/messy/`.

## 1. Headline: normalizer accuracy against the hidden truth key

The messy generator writes a truth key alongside the extract. The truth key is used only to score the normalizer, never as a model feature.

| Measure | Value | Meaning |
|---|---:|---|
| Values scored | 7,641,610 | Every mapped cell in every table |
| Column-map accuracy | 1.000 | Site column names → contract fields (e.g. `MRN`, `pt_id` → `patient_id`) |
| Overall value accuracy | 0.996 | Normalized value equals the truth value |
| **Auto-accept precision** | **0.9995** | Values accepted without review (confidence ≥ 0.92) that are correct |
| Sent to review | 0.32 % | Confidence 0.75–0.92, plus negation cues and all fuzzy matches |
| Left unmapped | 0.36 % | Kept as raw text with status `unmapped`, never dropped silently |
| Date accuracy | 0.998 | After per-column MDY/DMY inference |
| Diagnosis → target-class accuracy | 0.962 | The grouping that defines the dx_check label |
| Diagnosis → target-class auto precision | 1.000 | No auto-accepted diagnosis was put in the wrong class |
| Duplicate patients: recall / precision | 0.44 / 0.27 | 171 pairs flagged, 100 true duplicate groups. **Weak**, see §6 |

## 2. Rows in and out

| Table | Raw rows (site A + site B) | Rows after normalization | Quarantined |
|---|---:|---:|---:|
| patients | 2,813 + 2,287 = 5,100 | 5,100 | 0 (duplicates are flagged, not merged) |
| encounters | 13,962 + 11,161 | 25,123 | 0 |
| diagnoses | 37,096 + 29,796 | 66,892 | 0 |
| labs | 202,281 + 163,182 | 364,005 | 1,458 (1,006 with no lab name, 452 with an unrecognized lab name) |
| vitals | 64,495 + 296,185 (site B is long format) | 671,411 | 0 |
| medications | 100,893 + 80,126 | 181,019 | 0 |
| allergies | 842 + 712 | 1,554 | 0 |
| complications | 839 + 732 | 1,571 | 0 |

## 3. Mapping status by field (selected fields)

The fields where free text is hardest. All other fields were auto-mapped at 99–100 %.

| Field | n | % auto | % review | % unmapped |
|---|---:|---:|---:|---:|
| diagnoses (concept / ICD code / group) | 66,892 | 81.7 | 15.1 | 3.2 |
| encounters.chief_complaint | 14,688 | 90.4 | 1.6 | 8.0 |
| allergies.allergen | 1,554 | 84.2 | 11.1 | 4.7 |
| complications.recorded_time | 1,525 | 81.9 | 18.1 | 0.0 |
| patients.insurance | 5,090 | 95.8 | 2.6 | 1.6 |
| medications (name / class) | 181,019 | 98.1 | 1.0 | 1.0 |
| labs.lab_code | 352,994 | 99.9 | 0.0 | 0.1 |
| labs.value | 364,005 | 99.9 | 0.0 | 0.1 |
| vitals.value | 668,575 | 99.8 | 0.0 | 0.2 |

Diagnoses get the most review. That is deliberate: fuzzy matches are capped at confidence 0.91, so a typo such as
"cirhosis" is never auto-accepted. A person confirms it once in `config/review_decisions.csv`, and the decision is
then reused on every later load.

## 4. What sent values to review or left them unmapped (top patterns)

**Unmapped:** these are vague or non-clinical entries. The fix is a vocabulary decision, not a better matcher.

| Pattern | Example | Count |
|---|---|---:|
| Vague medication text | "home BP pill", "blood thinner", "water pill", "inhaler (unknown)" | 330–390 each |
| Placeholder diagnosis | "see note" | 504 |
| Chief complaint outside the contract list | "back pain" | 604 |
| Vital-sign sentinel values | "400", "150" in the wrong field | 555 / 346 |
| Unrecognized lab panel names | "Chem misc", "POC test" | 246 / 206 |

**Sent to review:** these are plausible matches that a person should confirm.

| Pattern | Example | Count |
|---|---|---:|
| Abbreviation with a dose | "CTX 1 g" (ceftriaxone), "dex 10mg" (dexamethasone: but dex also means dextrose) | 1,172 / 294 |
| Hedged diagnosis | "general malaise ?" (uncertainty cue) | 492 |
| Brand name with strengths | "Advair Diskus 250/50" | 262 |
| Long ICD descriptions near a curated concept | "Type 2 diabetes mellitus with diabetic peripheral angiopathy without gangrene" | 160 |
| History, not a current problem | "Personal history of nicotine dependence" | 191 |

## 5. Dates and units

**Date formats** were decided per column, never row by row:

- Site A is month-first (MDY) and site B is day-first (DMY).
- Each column's order was decided by the confirmed column map, and the unambiguous values agreed with it in every column: no column had a DMY-only value at site A or an MDY-only value at site B.
- Ambiguous values (day ≤ 12) were about a third of numeric dates. They are resolved by the column's order and are not guessed.
- One column, `site_b.complications.noted_on`, holds written months and ambiguous numbers mixed together, and no order could be decided from it. It was **flagged**, and its 276 ambiguous values (18 %) went to review with an MDY fallback.

**Unit conversions** were applied and recorded in provenance:

| Conversion | Rows |
|---|---:|
| Temperature °F → °C (`degF` and `F`) | 78,356 |
| Creatinine µmol/L → mg/dL | 8,295 |
| Glucose mmol/L → mg/dL | 8,274 |
| Weight lb → kg | 6,647 |
| Bilirubin µmol/L → mg/dL | 522 |
| D-dimer µg/mL FEU → ng/mL FEU | 467 |

One warning: site A's temperature column has no units. It was read as °F for the whole column, because 100 % of its values are above 50.

**Impossible values** were set to missing, kept in provenance, and never clipped:

| Measure | Rows |
|---|---:|
| SBP | 392 |
| HR | 383 |
| SpO2 | 383 |
| Hemoglobin = 0 | 159 |
| Potassium = 45 (missing decimal point) | 150 |
| Glucose = 9999 | 131 |
| Weight | 51 |

## 6. Duplicates

- No duplicate patient or encounter ids were found inside a site, and no birthdate conflicts.
- Across sites, 171 possible same-person pairs were flagged on matching birth date, sex and site. Only 44 % of the true duplicates were found, and 27 % of the flagged pairs were real.
- **Duplicates are flagged, never merged automatically.** Without a shared identifier such as an enterprise MPI or a name plus date of birth, linking records reliably is not possible. This is listed as a limitation in `design_notes.md` §18.
- For modeling, a missed duplicate is the same person counted twice. The split is grouped by patient, so a missed duplicate could put one person in both train and test. That would make the messy-variant estimates slightly optimistic. The synthetic run checks this with the truth key: 0 messy test patients were in clean training.

## 7. Effect on the models (from `runs/20261207-213426-full-r2`)

dx_check test results for the default model (LightGBM):

| Train → test | Top-1 | Top-3 | Macro AUROC | Agreement AUROC |
|---|---:|---:|---:|---:|
| clean → clean | 0.600 | 0.872 | 0.911 | 0.759 |
| messy → messy | 0.586 | 0.867 | 0.907 | 0.747 |
| clean → messy | 0.586 | 0.867 | 0.907 | 0.753 |

The rough data costs about 1–2 points of top-1 accuracy and about 0.01 agreement AUROC, after normalization. The full grid for all four models is in
`clean_vs_messy.parquet` and in the R report.

## 8. What a real-data team should do with this report

1. Confirm the column map, and every `proposed` row in it, before the first load.
2. Work through `review_queue.csv` by frequency. The top 20 terms cover most review rows. Record the decisions in
   `config/review_decisions.csv`, so they are reused instead of being asked again.
3. Decide on the vague-medication and placeholder-diagnosis patterns in §4. They should stay unmapped unless a pharmacist or clinician confirms a mapping.
4. Treat any column flagged in the date-format table as unusable until its format is confirmed.
5. Get a shared patient identifier if possible. Without one, the duplicate rate stays unknown.
