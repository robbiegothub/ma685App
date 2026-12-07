# Raw sources and the normalization layer (shared contract, round 2)

The real extract will carry the same 7 variable groups as the contract, but with **different column
names and messy values**. The normalization layer (`src/ma685/normalize/`) turns a raw extract into
contract tables plus a provenance log. The messy synthetic generator (`generate.py --messy`) writes
extracts in exactly this raw form, together with a hidden truth key, so the normalizer can be scored.

```
raw extract dir/                       e.g. data/synthetic/output_messy/
  <site>/                              one folder per source system (site_a, site_b, ...)
    patients.csv  encounters.csv  diagnoses.csv  labs.csv  vitals.csv
    medications.csv  allergies.csv  complications.csv
  truth/                               ONLY in synthetic extracts; the normalizer must never read it
    columns.yaml                       site -> file -> raw column -> contract field (or "split:sbp/dbp" etc.)
    values.parquet                     site, file, line, field, true_value (contract value)
    duplicates.csv                     groups of raw patient ids that are the same person
    README.md
```

## Rules for raw files
- CSV, UTF-8, header row. Every value is read as **text** (`dtype=str`). Typing is the normalizer's job.
- File names are fixed per variable group (above); **column names differ by site** and may be abbreviated,
  differently cased, or use synonyms (`pt_age`/`age`, `HeartRate`/`heart_rate`/`HR`, `Dx`/`diagnosis`).
- Row identity: `row_id = "<site>:<file stem>:<1-based data line number>"`. No extra key column is needed,
  and the truth key is indexed by (site, file, line).
- A site may store vitals **wide** (one row per time point: `HeartRate, BP, RespRate, ...`) or **long**
  (`measure, value, unit, time`). The column map says which (`layout: wide|long`).
- Free text is allowed in: diagnosis, medication, lab name, allergen, reaction, chief complaint,
  disposition, admission type, complication, and all demographic categories.

## Messiness the generator produces and the normalizer must handle
| Problem | Examples | Normalizer behavior |
|---|---|---|
| Column names | `pt_age`, `HeartRate`, `Dx`, `DOB`, `ResultDT`, `Lab Result` | fuzzy name match + type/value checks -> `config/column_map.yaml` proposals; unmapped REQUIRED field -> error |
| Synonyms / overlapping concepts | "liver failure", "ESLD", "stage 4 cirrhosis", "decompensated cirrhosis" | map to the specific concept and keep its group (decompensation concepts -> `liver_decompensation`, compensated cirrhosis -> `chronic_liver_disease`, its parent); never silently merge specifics |
| Typos / abbreviations | "cirhosis", "pnuemonia", "CHF exac", "afib", "HTN", "PCN" | abbreviation dict -> synonyms -> fuzzy; confidence per match; low confidence -> review queue (kept, not dropped) |
| Codes mixed with text | "I50.9", "i509", "CHF (I50.9)" | ICD pattern extraction; code wins over text when both present and consistent; conflict -> review |
| Dates | ISO, `MM/DD/YYYY`, `DD/MM/YYYY`, "12 Mar 2023 14:05", with/without time, with/without tz offset | infer format PER (site, file, column) from unambiguous values (day > 12); ambiguous columns flagged, never guessed row by row; tz-aware -> local naive |
| Event order | result before order, visit before birth | flag + quarantine per `quality/` rules |
| Units | degF/degC, lbs/kg, glucose mmol/L vs mg/dL, creatinine umol/L | convert to contract unit; unknown unit -> review |
| Combined / special values | BP "120/80", "<0.5", ">1000", "pending", "see note", "12.3 H" | split; censored -> value at limit + `censored` method; pending -> NOT a result (no value, no known_time) |
| Impossible values | HR 400, temp 45 degC, weight 900 kg | NA + flag (not clipped) |
| Duplicates / conflicts | same person under two ids; two different birthdates | flag groups, never auto-merge; conflicting fields listed in the report |

## Normalizer outputs
- Contract tables (`docs/data_contract.md`), each row with `row_id`.
- `provenance` table (contract): one row per normalized field value: raw value, normalized value, method,
  confidence, status (`auto` / `review` / `unmapped` / `rejected` / `confirmed`), source column.
- Review queue: `review_queue.csv` = provenance rows with status `review` or `unmapped`, plus the top 3
  candidate matches, for a human to confirm. Confirmed decisions are stored (e.g.
  `config/review_decisions.csv`) and re-applied on the next load.
- Data quality report (JSON + Markdown): % auto-mapped, % to review, % unmapped per field; unmapped terms
  by frequency; date-format decisions and ambiguity counts per column; unit conversions; impossible
  values; duplicates and conflicts; rows quarantined.

## The same layer cleans RN input in the app
`POST /check-diagnosis` accepts the same free-text, flexible-date, mixed-unit entries. The API calls the
same `normalize_record()` used for raw extracts, so training and serving clean identically.

## Vocabulary tables (`data/vocab/`, committed, curated; codes are real ICD-10-CM / LOINC / RxNorm)
| File | Columns |
|---|---|
| `diagnoses.csv` | concept_id, preferred_term, icd10, group, specificity (specific/grouping), synonyms (`;`-separated), abbreviations (`;`), grouping_note |
| `meds.csv` | rxnorm, ingredient, drug_class (contract DRUG_CLASSES), synonyms (`;`), brands (`;`) |
| `labs.csv` | lab_code (contract), loinc, preferred_name, synonyms (`;`), contract_unit, accepted_units (`;`) |
| `allergens.csv` | allergen_id, preferred_term, allergen_type (contract), rxnorm (if a drug), synonyms (`;`) |
| `abbreviations.csv` | abbreviation, expansion, domain (dx/med/lab/allergy/general), note |
| `groups.csv` | group, display, parent_group, note. Hierarchy for overlapping concepts. dx_check target ids (`config/diagnosis_targets.yaml`) are groups here. |

`group` values for dx_check targets MUST equal the ids in `config/diagnosis_targets.yaml`. Overlapping
concepts (cirrhosis vs. liver failure) are separate rows with their own `concept_id`, related through
`group`/`parent_group` (e.g. ESLD, liver failure, hepatic encephalopathy, decompensated cirrhosis ->
`liver_decompensation`; compensated cirrhosis -> `chronic_liver_disease`, the parent group). The reason for
each grouping goes in `grouping_note`.

Optional: the full public CMS ICD-10-CM code file in `data/vocab/external/` (gitignored, fetched by
`scripts/fetch_icd10cm.py`) widens code lookup and fuzzy search, but curated synonyms take precedence.
