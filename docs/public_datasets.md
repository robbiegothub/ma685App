# Public stand-in datasets: evaluation notes

Research notes on public datasets that could stand in for real data while it is missing. Checked against the official pages on 2026-12-07.
- Scope: whether each source can feed `load_raw()` (the adapter) for the 8 tables in `docs/data_contract.md`, and whether it supports the two tasks:
  - **T1** ED admission, predicted at triage + 60 min
  - **T2** 30-day unplanned readmission, predicted at discharge
- Nothing was downloaded. Only public web pages were read.
- **UNVERIFIED** marks anything not confirmed on an official page. Usually these points need a look at the actual files.

---

## 0. Summary table

| Source | Access | Size | T1 (ED admit at triage) | T2 (30-day readmit) | Use for |
|---|---|---|---|---|---|
| MIMIC-IV Clinical Database Demo v2.2 | Open, ODbL 1.0 | 100 patients, 15.5 MB | partial: needs the ED demo | shape only: very few events | testing the adapter shape (hosp side) |
| MIMIC-IV-ED Demo v2.2 | Open, ODbL 1.0 | same 100 subject_ids, 111.8 KB | shape only | no | testing the adapter shape (ED side) |
| MIMIC-IV v3.1 + MIMIC-IV-ED v2.2 (full) | Credentialed + CITI + DUA, per person | 364,627 patients; ~425k ED stays | yes | yes (in-system readmissions only) | real modelling, if the team gets credentialed |
| Synthea (v4.0.0 / master) | Apache-2.0 code; output is synthetic | unlimited | weak | weak / partial | volume and load testing |
| eICU-CRD Demo v2.0.1 | Open, ODbL 1.0 | >2,500 ICU unit stays | no (ICU only) | no / weak | not recommended |
| Xie et al. 2022 benchmark (code) | GPL-3.0 code; needs full MIMIC | 441,437 ED visits | reference definitions | no | outcome and feature definitions to compare against |

---

## 1. MIMIC-IV Clinical Database Demo (PhysioNet)

**Sources:** https://physionet.org/content/mimic-iv-demo/ and https://physionet.org/content/mimic-iv-demo/2.2/

### Access and size
- **Version:** 2.2 (current), released 2023-01-31.
  - Earlier version: 1.0 (2022-06-22).
  - DOI for v2.2: 10.13026/dp1f-ex47. "Latest" DOI: 10.13026/ng9m-3n32.
- **License:** Open Data Commons Open Database License v1.0 (ODbL).
- **Access:** open. The page says anyone can access the files as long as they follow the license.
  - No credentialing, CITI training or DUA is required.
  - Whether a PhysioNet login is needed to download is UNVERIFIED. Open projects are normally downloadable without one.
- **ODbL obligations:**
  - Give attribution: cite the demo and PhysioNet.
  - Share-alike applies if we publicly use or distribute an adapted database. That is not an issue for internal coursework.
  - (General ODbL terms. Not a PhysioNet-specific reading.)
- **Size:** 100 patients. The page gives 15.5 MB "uncompressed"; the files themselves are `.csv.gz`. The ZIP is 15.4 MB.
- **Patient selection:**
  - Restricted to `anchor_year_group` 2011–2013 or 2014–2016, to overlap with MIMIC-CXR v2.0.0. The first 100 eligible `subject_id`s were taken; subject IDs are random, so this is a random subset.
  - Whether all 100 had ICU stays is UNVERIFIED. If they did, the cohort is skewed toward sicker patients.
- **Number of admissions and ED stays in the demo:** UNVERIFIED (not stated on the page).
- **Schema:** "identical schema and structure" to the equivalent MIMIC-IV version, which is 2.2. The full dataset is now 3.1, so watch for small version differences.
  - v3.1 restored some lab `itemid`s that v3.0 had changed. See section 3.
- **De-identification:**
  - Dates are shifted per patient, which removes seasonality, day of week and year.
  - IDs are randomized.
  - No free-text notes.
  - Dose columns are numeric only.
- **Files:** `LICENSE.txt`, `README.txt`, `SHA256SUMS.txt`, `demo_subject_id.csv`, plus two folders:
  - `hosp/` (22 files): `admissions`, `d_hcpcs`, `d_icd_diagnoses`, `d_icd_procedures`, `d_labitems`, `diagnoses_icd`, `drgcodes`, `emar`, `emar_detail`, `hcpcsevents`, `labevents` (1.9 MB gz), `microbiologyevents`, `omr`, `patients`, `pharmacy`, `poe`, `poe_detail`, `prescriptions`, `procedures_icd`, `provider`, `services`, `transfers`.
  - `icu/` (9 files): `caregiver`, `chartevents` (5.3 MB gz), `d_items`, `datetimeevents`, `icustays`, `ingredientevents`, `inputevents`, `outputevents`, `procedureevents`.
- **Not included:**
  - The ED module, which is a separate demo (section 2).
  - Notes.
  - An **allergy table**: none exists in hosp or icu (confirmed from the hosp module page and the file list).

### Fit table: demo hosp/icu alone, without the ED demo
Column documentation: https://mimic.mit.edu/docs/iv/ (table pages under `/docs/iv/modules/...html`).

| Contract table | Source tables/fields | Fit | Notes |
|---|---|---|---|
| `patients` | `patients` (gender, anchor_age, anchor_year, anchor_year_group, dod) + `admissions` (race, language, insurance, marital_status) | partial | See the patients bullets below this table. |
| `encounters` (inpatient) | `admissions` (hadm_id, admittime, dischtime, admission_type, admission_location, discharge_location, edregtime, edouttime) | good for inpatient | See the encounters bullets below this table. |
| `encounters` (ED) | `admissions.edregtime/edouttime`, only for admitted patients | partial | Non-admitted ED visits, triage, acuity, chief complaint and disposition all need the ED demo (section 2). |
| `diagnoses` | `diagnoses_icd` (hadm_id, seq_num, icd_code, icd_version) | good | Has ICD-9 and ICD-10. No recorded time, so known_time = dischtime + coding_lag. |
| `labs` | `labevents` (itemid → `d_labitems`, charttime, storetime, valuenum, valueuom, ref_range_lower/upper, flag, priority, specimen_id, order_provider_id, hadm_id) | good | Timing in section 1b. Map itemid → our 12 `lab_code`s. LOINC is UNVERIFIED in `d_labitems` for this version. |
| `vitals` | `icu/chartevents` (ICU only); `hosp/omr` (outpatient BP/weight, date only) | partial | No ED or ward vitals without the ED demo. No triage source. |
| `medications` | `prescriptions` (starttime, stoptime, drug, ndc, gsn, route, poe_id); `emar` (charttime = administered, scheduletime, storetime = documented); `pharmacy`; `poe` | partial | See the medications bullets below this table. |
| `allergies` | none | **missing** | No structured allergy table in MIMIC-IV hosp/icu. (Free-text notes are credentialed only and are not in the demo.) |
| `complications` | none as a table; derive from `diagnoses_icd` codes (e.g. sepsis, AKI, C. diff, VTE, falls) | partial / derived | No present-on-admission flag (UNVERIFIED), so hospital-acquired and pre-existing can't be told apart. recorded_time = dischtime + lag. |

**`patients` details**
- No birth date. Use `birth_year ≈ anchor_year − anchor_age`. Ages over 89 are recorded as 91.
- Ethnicity is embedded in the race string (e.g. "HISPANIC/LATINO - …").
- `dod` → `death_time`, but it is a date only. Out-of-hospital deaths are censored 1 year after discharge.
- Insurance and marital status can change between stays, so take the latest value.

**`encounters` (inpatient) details**
- `admission_type` has 9 values. Map them as follows:
  - ELECTIVE and SURGICAL SAME DAY ADMISSION → elective
  - URGENT → urgent
  - EW EMER. and DIRECT EMER. → emergency
  - observation types → other
  - Treat this mapping as an assumption to review.
- `discharge_location` (13 values) maps cleanly to our vocabulary.
- No outpatient encounters. Outpatient labs exist in `labevents` without an encounter.

**`medications` details**
- No home med list without the ED demo.
- No explicit discharge-prescription flag (UNVERIFIED; not stated on the prescriptions page).
- eMAR was rolled out 2011–2013 and is not available for all patients.
- `drug_class` needs an NDC/GSN → class map.

### 1b. Timing fields → contract

| Contract field | MIMIC source | Notes |
|---|---|---|
| `labs.collect_time` | `labevents.charttime` | Docs: charttime is "usually the time of specimen collection" and is usually well before the result is available. |
| `labs.result_time` (KNOWN TIME) | `labevents.storetime` | Docs: when the result "was made available in the laboratory system", i.e. when care providers could see it. |
| `labs.order_time` | none in `labevents` | Possibly through `poe` (ordertime) if lab orders are there. UNVERIFIED: the docs don't say lab orders are in `poe`. Leave null. |
| `labs.lab_context` | derived | No triage-protocol flag exists. See the lab_context bullets below this table. |
| `medications.recorded_time` | `emar.storetime` (administered); `poe.ordertime` via `prescriptions.poe_id` (ordered, UNVERIFIED join quality); fallback `prescriptions.starttime` | Using starttime as recorded_time is an approximation. Mark it in the data-quality report. |
| `diagnoses.recorded_time` | none | → `dischtime` + coding_lag. |
| `encounters.start/end` | `admittime` / `dischtime` | Check for admittime < edouttime overlaps on ED-admitted patients (UNVERIFIED how common). |

**`labs.lab_context` derivation**
- Lab charttime inside an ED stay window → `ordered`.
- Lab outside any stay, with null hadm_id → `outpatient`.
- `triage` cannot be identified.
- The hosp module page confirms `labevents` includes outpatient labs. Whether it includes ED-drawn labs is UNVERIFIED. The labevents page implies ED labs have an "associated ED stay identifier". Join to `edstays` by subject_id and time window.

### Task support (demo)
- **T1:** not without the ED demo. With it, the data has the right shape, but there are only about 100 patients, so it is not usable for modelling.
- **T2:** labels can be built (index = dischtime; next `admittime` within 30 days with a non-elective type). With 100 patients the number of events will be tiny, probably single digits to low tens (UNVERIFIED). Use it to test the shape only.

---

## 2. MIMIC-IV-ED Demo (PhysioNet)

**Sources:** https://physionet.org/content/mimic-iv-ed-demo/ and https://physionet.org/content/mimic-iv-ed-demo/2.2/

### Access and size
- **Version:** 2.2 (the only version), released 2023-02-08. "Latest" DOI: 10.13026/edf9-9g37. Derived from MIMIC-IV-ED v2.2.
- **License:** ODbL 1.0. **Access:** open, with no credentialing.
- **Size:** 111.8 KB (ZIP 95.5 KB).
- **Patients:** 100. The page says the **same `subject_id` set as the MIMIC-IV Clinical Database Demo** was used, and the two are linkable by `subject_id`. All 6 ED tables are included.
- **Number of ED stays:** UNVERIFIED (not stated).
- **Do all 100 demo patients have an ED stay?** UNVERIFIED.
- **Files in `ed/`:** `edstays` (6.1 KB), `triage` (5.4 KB), `vitalsign` (14.9 KB), `medrecon` (38.7 KB), `pyxis` (12.1 KB), `diagnosis` (8.8 KB). All `.csv.gz`.
- **Date-shift consistency with the hosp demo:**
  - Presumed consistent per subject, because the docs say the modules link. Not explicitly stated on the demo page.
  - First adapter test: check that `edstays.hadm_id` ↔ `admissions.hadm_id`, and that the `intime`/`outtime` vs `admittime` ordering makes sense.

### Fit table: ED demo + MIMIC-IV demo combined

| Contract table | Source tables/fields | Fit | Notes |
|---|---|---|---|
| `patients` | `edstays.gender`, `edstays.race` + hosp `patients`/`admissions` | partial | Same gaps as section 1. Non-admitted ED patients have no language or insurance in the ED tables. |
| `encounters` (ED) | `edstays` (stay_id, subject_id, hadm_id, intime, outtime, arrival_transport, disposition) + `triage.acuity`, `triage.chiefcomplaint` | good | See the ED encounter bullets below this table. |
| `encounters` (inpatient) | hosp `admissions` | good | `linked_ed_encounter_id` ← `edstays.stay_id` where `edstays.hadm_id` = `admissions.hadm_id`. |
| `diagnoses` | ED `diagnosis` (stay_id, seq_num, icd_code, icd_version, icd_title) + hosp `diagnoses_icd` | good | ED diagnoses known at ED outtime (+ lag). Not usable as T1 features for the current visit (known only at end). |
| `labs` | hosp `labevents` joined to ED stay by time window | partial | No triage-lab flag. No order_time. Timing in section 1b. |
| `vitals` | `triage` (temperature, heartrate, resprate, o2sat, sbp, dbp, pain) → source = `triage`; `vitalsign` (charttime + same vitals + rhythm) → source = `repeat` | good (with caveats) | See the vitals bullets below this table. |
| `medications` | `medrecon` (charttime, name, gsn, ndc, etccode, etcdescription) → `home`; `pyxis` (charttime, name, gsn) → `administered` (ED); hosp `prescriptions`/`emar` | partial | See the medications bullets below this table. |
| `allergies` | none | **missing** | |
| `complications` | derived from ICD only | partial | As in section 1. |

**ED `encounters` details**
- `acuity` = ESI 1–5.
- `chiefcomplaint` is de-identified free text. Map it to our 9-value vocabulary with keywords.
- `disposition` values: HOME, ADMITTED, TRANSFER, LEFT WITHOUT BEING SEEN, ELOPED, LEFT AGAINST MEDICAL ADVICE, EXPIRED, OTHER. Map them as follows:
  - HOME → discharged
  - ADMITTED → admitted
  - TRANSFER → transferred
  - LWBS and ELOPED → left_without_being_seen
  - AMA → other
  - EXPIRED → died
- `arrival_transport` has no contract field. It could be added as a triage feature (walk-in, ambulance, helicopter, …).

**Vitals details**
- Triage temperature is in °F, and some values were recorded in °C: convert and range-check.
- `pain` is text and may be non-numeric: parse it.
- Whether `vitalsign` also repeats the triage set is UNVERIFIED. Dedupe rows whose charttime is near intime.

**Medications details**
- `medrecon.charttime` is when the reconciliation was charted, usually at ED arrival. Good for `recorded_time`.
- `etcdescription` gives a drug class (Enhanced Therapeutic Class), which helps with `drug_class` mapping.
- `pyxis.charttime` is the "closest approximation" to administration time. These are dispensations, not confirmed administrations.
- No discharge meds.

### Timing fields → contract (ED)
- **`encounters.triage_time`: no triage timestamp exists.**
  - The triage docs say there is no time associated with triage observations.
  - The closest approximation is `edstays.intime`.
  - → Set `triage_time = intime`. The T1 cutoff becomes `intime + 60 min`.
  - Document this as an ASSUMPTION. Triage vitals are treated as known at intime, which is optimistic by however long triage really takes.
- **`vitals.charttime`:**
  - triage rows → `intime` (proxy)
  - `vitalsign` rows → `charttime`
- **`labs`:**
  - `collect_time` = `labevents.charttime`
  - `result_time` = `labevents.storetime`
  - The leakage guard must use storetime. Expect few labs with storetime < intime + 60 min.
- **`medications.recorded_time`:** `medrecon.charttime` (home); `pyxis.charttime` (administered).
- **`ed_disposition` (T1 label):** from `edstays.disposition` (or `hadm_id` not null), known at `outtime`. It never becomes a feature.
- See https://mimic.mit.edu/docs/iv/modules/ed/triage.html, https://mimic.mit.edu/docs/iv/modules/ed/edstays.html and https://mimic.mit.edu/docs/iv/modules/ed/vitalsign.html

### Task support (both demos together)
- **T1:**
  - Every field the label and features need exists: disposition, acuity, triage vitals, chief complaint, prior visits, labs with storetime.
  - With about 100 patients, it is only good for **end-to-end adapter, cohort and leakage-guard tests**, not for performance numbers.
- **T2:** same as section 1. The ED tables add prior ED visits as features.

---

## 3. Full MIMIC-IV v3.1 and MIMIC-IV-ED v2.2

**Sources:**
- https://physionet.org/content/mimiciv/ (v3.1, 2024-10-11; versions 0.3, 0.4, 1.0, 2.0, 2.1, 2.2, 3.0, 3.1)
- https://physionet.org/content/mimic-iv-ed/ (v2.2, 2023-01-05; versions 1.0, 2.0, 2.2)

### Access terms (both projects)
- **License:** PhysioNet Credentialed Health Data License 1.5.0. **DUA:** PhysioNet Credentialed Health Data Use Agreement 1.5.0.
- The Files section requires:
  1. a credentialed PhysioNet user
  2. the **CITI "Data or Specimens Only Research"** course
  3. a signed DUA **for each project** (MIMIC-IV and MIMIC-IV-ED separately)
- **CITI course** (https://physionet.org/about/faqs/):
  - Choose the affiliation "Massachusetts Institute of Technology Affiliates", then the "Data or Specimens Only Research" course.
  - It is free under that affiliation.
  - Upload the completion report in the PhysioNet profile under Training.
- **Credentialing:**
  - A PhysioNet reviewer checks for a legitimate research interest.
  - Approval typically takes **1–2 weeks**, with no expedited option.
  - A reference may be emailed if the application is pending for more than a week.
  - Linking an institutional email or ORCID helps.
  - Whether a student must name their supervisor or instructor as the reference is UNVERIFIED. It is commonly done, but no official statement was found.
- **Per-person access:** the FAQ says each user needs their own access, and sharing data within teams or classes is not permitted. → **Every team member who touches the data needs their own credentialing, CITI and DUA.**
- **Key DUA 1.5.0 clauses** (https://physionet.org/about/licenses/physionet-credentialed-health-data-license-150/):
  1. No attempt to identify individuals or institutions.
  2. Take reasonable care not to disclose identity in publications.
  3. **"will not share access to PhysioNet restricted data with anyone else."**
  5. Report found identifiers to PHI-report@physionet.org.
  6. Use for lawful scientific research only.
  8. Contribute code associated with publications to an open repository.
  9. Obligations survive termination.
  - No explicit clause on sharing derived data. Treat row-level derivatives as restricted.

### LLM and online-service guidance (important for this project)
**Current post:** "Use of MIMIC Data with Large Language Models and Online Services", 2025-09-24: https://physionet.org/news/post/llm-responsible-use/
- The DUA prohibits sharing access with third parties. This **includes sending data through APIs and using it on online platforms.** It covers MIMIC-III, MIMIC-IV, MIMIC-CXR and derivatives.
- Required:
  - MIMIC data must not be stored or retained by third-party LLM services (zero data retention).
  - Researchers are responsible for compliance.
- Strongly recommended: locally deployed LLMs.
- For cloud or API use, verify all three:
  - zero data retention
  - no training on the data
  - no human review
- It warns that "zero retention" claims may not be enough (logging, caching), and that many services retain data by default.
- If a service can't be fully verified, don't use it. PhysioNet endorses no platform.

**Older post:** "Responsible use of MIMIC data with online services like GPT", 2023-04-18: https://physionet.org/news/post/gpt-responsible-use
- It explicitly names "online platforms like ChatGPT" as prohibited.
- It listed Azure OpenAI (with human-review opt-out), Amazon Bedrock, Vertex AI Gemini and Anthropic Claude as options.
- The page has no superseded notice. The 2025 post is stricter and more recent; follow the 2025 post.

The FAQ repeats that a "zero data retention policy" is required, and that local models are unrestricted.

**Implication for us:**
- Credentialed MIMIC rows must **not** be pasted into, or read by, chat assistants or cloud coding agents unless the team has verified the 2025 conditions for that specific service and account. Ask the instructor to confirm.
- The **open demos (ODbL) are not under the DUA**, so they can be used with any tooling.

### Size and scope
- **MIMIC-IV v3.0 figures:** 364,627 patients, 546,028 hospitalizations, 94,458 ICU stays.
- **MIMIC-IV-ED:** about 425,000 ED stays, 2011–2019.
- Total download size: not stated on the pages (UNVERIFIED).
- **v3.1** was a bug-fix release:
  - It restored lab `itemid`s changed in v3.0.
  - It removed 2 orphan `subject_id`s.
  - Tables affected: `d_labitems`, `labevents`, `diagnoses_icd`, `drgcodes`, `microbiologyevents`, `omr`, `transfers`, `icustays`.
- ED data lives in MIMIC-IV-ED, and notes in MIMIC-IV-Note. Both are separate credentialed projects.

### Fit table and timing
- **Same as sections 1 and 2.** The demos share the schema.
- `allergies` stays **missing** in structured form.
  - Discharge summaries in MIMIC-IV-Note (separate project, separate DUA) contain an allergies section in free text. Parsing it would be extra work. UNVERIFIED format.
- Discharge medications are likewise only in note text (UNVERIFIED).

### Task support
- **T1: yes.**
  - Label from `edstays.disposition` or `hadm_id`.
  - Triage features from `triage` + `edstays`, with triage_time = intime.
  - Labs from `labevents` with storetime < intime + 60 min.
  - Prior visits from `edstays`/`admissions`.
- **T2: yes**, for readmissions back to the same hospital only. Out-of-system readmissions are invisible.
  - Unplanned = non-elective `admission_type` (mapping is an ASSUMPTION).
  - Death censoring uses `dod`, which is limited to 1 year after discharge.

---

## 4. Synthea (synthetic patient generator)

**Sources:**
- https://github.com/synthetichealth/synthea
- https://github.com/synthetichealth/synthea/releases
- https://github.com/synthetichealth/synthea/wiki/CSV-File-Data-Dictionary (last edited 2026-05-25)
- https://github.com/synthetichealth/synthea/wiki/Generic-Module-Framework:-States
- `synthea.properties` on master: https://raw.githubusercontent.com/synthetichealth/synthea/master/src/main/resources/synthea.properties

### Access and size
- **License:** Apache-2.0 (Copyright 2017–2025 The MITRE Corporation). The output is synthetic, so there are no privacy or DUA constraints and it is safe with any tooling.
- **Releases:**
  - v4.0.0, "05 Mar"; the year is not shown and is probably 2026 (UNVERIFIED). It added US Core 7, dropped JDK 11 and needs JDK 17+.
  - Earlier: v3.4.0 ("05 Nov") and v3.3.0 ("06 Sep").
  - A rolling `master-branch-latest` build (25 Nov) is marked "Latest".
- **Requires Java JDK 17+.** JDK 17 or 25 LTS is recommended.
- **Default output** (`synthea.properties` on master):
  - `exporter.fhir.export = true` (FHIR R4, US Core)
  - `exporter.csv.export = false`: **CSV must be switched on**
  - `exporter.years_of_history = 10`
  - `generate.timestep = 604800000` (one week)
- **Size:** unlimited. The population size is set per run.

### CSV contents relevant to us
The 18 CSV files: allergies, careplans, claims, claims_transactions, conditions, devices, encounters, imaging_studies, immunizations, medications, observations, organizations, patients, payer_transitions, payers, procedures, providers, supplies.
- **`patients.csv`:**
  - Has Id, BirthDate, DeathDate, Marital, Race, Ethnicity, Gender, plus fake names, SSN and address.
  - **No language.**
  - Payer comes from `payer_transitions` / `encounters.Payer`.
- **`encounters.csv`:**
  - Has Id, Start, Stop, Patient, Payer, `EncounterClass`, Code, Description, ReasonCode, ReasonDescription.
  - EncounterClass values: **emergency**, inpatient, ambulatory, outpatient, wellness, urgentcare.
  - **No** triage time, acuity, chief complaint (ReasonCode SNOMED is a weak proxy), ED disposition, admission type, discharge disposition, or ED→admission link.
- **`conditions.csv`:**
  - Has Start, Stop, Patient, Encounter, System, Code, Description.
  - **Codes are SNOMED-CT, not ICD.**
  - A maintainer said there is no ICD-10 in the CSV export, and suggested post-processing with a mapping file.
  - FHIR export can add ICD-10 as a translation if `exporter.code_map.icd10-cm` points to a map. It is commented out by default, and one user reported it not working. UNVERIFIED.
  - Source: https://github.com/synthetichealth/synthea/discussions/1533 (seen via mirror).
- **`observations.csv`:**
  - Has Date, Patient, Encounter, Category, Code (LOINC), Description, Value, Units, Type (numeric/text).
  - Category includes `laboratory` and `vital-signs` (also exam, procedure, social-history).
  - **One timestamp only.**
- **`medications.csv`:**
  - Has Start, Stop, Patient, Encounter, Code (RxNorm), Description, ReasonCode, cost columns.
  - No home/ordered/administered/discharge distinction. No recorded time.
- **`allergies.csv`:**
  - Has Start, Stop, Patient, Encounter, Code, System (RxNorm for drugs, else SNOMED), Description.
  - Type: allergy or intolerance.
  - Category: drug, medication, food or environment.
  - Reaction1/Description1/**Severity1 (MILD/MODERATE/SEVERE)**, Reaction2/…

### Fit table

| Contract table | Synthea source | Fit | Notes |
|---|---|---|---|
| `patients` | `patients.csv` (+ `payer_transitions`) | good | No language. Race and ethnicity map fine. DeathDate → death_time. |
| `encounters` | `encounters.csv` | partial | See the encounters bullets below this table. |
| `diagnoses` | `conditions.csv` | partial | SNOMED only. Needs SNOMED→ICD-10-CM mapping. The NLM map needs a UMLS licence (UNVERIFIED for current terms). seq_num and principal diagnosis are missing. |
| `labs` | `observations.csv` where Category = laboratory | partial | See the labs bullets below this table. |
| `vitals` | `observations.csv` where Category = vital-signs | partial | No triage/repeat source. Which vitals are present (SpO2, temperature, pain) is UNVERIFIED. Probably one set per encounter. |
| `medications` | `medications.csv` | partial | Start/Stop only. Source type is missing. RxNorm → `drug_class` needs a map. |
| `allergies` | `allergies.csv` | **good** | allergen = Description; Category → allergen_type; Reaction1 → reaction; Severity1 → severity; Start → recorded_time. |
| `complications` | none (some SNOMED conditions could be mapped) | missing / derived | |

**`encounters` details**
- start/end = Start/Stop, and the class maps.
- triage_time, acuity, chief_complaint, ed_disposition, admission_type, discharge_disposition and linked_ed_encounter_id are all missing.
- ED → admission must be inferred heuristically: an inpatient Start at or near an emergency Stop.

**`labs` details**
- LOINC is available.
- Only one time (`Date`), so `collect_time = result_time = Date`, and `order_time` is null.
- No reference range or abnormal flag.
- Whether troponin and lactate exist is UNVERIFIED.

### Timing
- **No realistic triage-vs-later-lab timing.**
  - Each observation has one `Date`.
  - Inside a module, the clock advances mainly through Delay states (and optional Procedure durations), with a coarse one-week simulation step between encounters.
  - So most observations in an encounter likely share the encounter timestamp (UNVERIFIED in detail; inferred from the States wiki).
- There is no ESI and no triage step. Leakage-guard tests that need "lab ordered before cutoff, resulted after" cannot be exercised with raw Synthea output. Our own generator, or a post-processing step, would have to add the offsets.

### Task support
- **T1: weak.**
  - Emergency encounters exist, but triage fields are missing and disposition must be inferred.
  - Admission is driven by module logic, so model performance would be meaningless.
- **T2: weak / partial.**
  - Inpatient encounters exist, so 30-day labels can be computed.
  - Readmission patterns are not calibrated to real ones.
  - There is no elective/unplanned flag. A heuristic from the encounter Code is possible (UNVERIFIED).
- **Best use:** volume, performance and load testing of the pipeline, plus the allergies table. It is not a substitute for clinical realism.

---

## 5. Other options (brief)

### eICU-CRD Demo v2.0.1
- Source: https://physionet.org/content/eicu-crd-demo/
- Published 2021-05-06 (from eICU-CRD v2.0). ODbL 1.0, open access.
- More than 2,500 ICU unit stays from 20 hospitals (2014–2015). 130.6 MB. 31 tables, including `allergy`, `lab`, `medication`, `diagnosis`, `vitalPeriodic`, `admissionDrug`.
- **ICU only. No ED data.** Lab and other times are minute offsets from unit admission (UNVERIFIED column semantics).
- Not useful for T1.
- For T2, the timing between hospital stays is UNVERIFIED and likely insufficient.
- Only real use: an **allergy-table shape example**. **Not recommended.**

### Xie et al. 2022 MIMIC-IV-ED benchmark
- Paper: Sci Data 9:658, doi:10.1038/s41597-022-01782-9; text at https://pmc.ncbi.nlm.nih.gov/articles/PMC9610299/
- Code: https://github.com/nliulab/mimic4ed-benchmark (GPL-3.0)
- **Tasks:** hospitalization, critical outcomes, 72-hour ED reattendance.
- **Cohort:** 441,437 adult ED visits.
- **Hospitalization outcome:** an inpatient admission immediately following the ED visit. ED-observation patients count only if they were eventually admitted.
- **Triage predictors:** triage vitals, pain, ESI acuity, chief complaint, comorbidities, age. **No labs** as predictors.
- **Requirements:** the README targets **MIMIC-IV 1.0 + MIMIC-IV-ED 1.0**. Compatibility with 3.1/2.2 is UNVERIFIED. Data is not included, so credentialed access is required. The demos are not mentioned.
- **Relevance:**
  - It is directly comparable to our T1 (a triage-time admission model) and is a good reference for outcome definitions and baselines.
  - Do **not** copy code into our repo without accepting GPL-3.0 obligations. Reuse the definitions, not the code.
- Not a data source itself.

---

## 6. Recommendation
1. **Now (no approvals beyond the download):** use the **MIMIC-IV demo v2.2 + MIMIC-IV-ED demo v2.2**, both open under ODbL and about 15.6 MB total, to build and test the **adapter shape**. It exercises:
   - the real triage → disposition → admission linkage (`edstays.hadm_id`)
   - lab charttime-vs-storetime timing
   - home meds (`medrecon`)
   - ED and inpatient diagnoses
   - messy text fields (chief complaint, pain, °F/°C)
   - These tables are documented gaps that the data-quality report should flag: allergies, complications, discharge meds, outpatient encounters, triage_time.
2. **For volume:**
   - Use **our own generator**, which can emit every contract field, including triage-vs-ordered labs with order/collect/result offsets.
   - Optionally add **Synthea** (Apache-2.0) for population-scale load and realism of chronic-disease histories and allergies. Its CSVs need SNOMED→ICD mapping, and it has no triage or timing realism.
3. **Real modelling stand-in:** full MIMIC-IV v3.1 + MIMIC-IV-ED v2.2. Pursue it only if the team accepts per-person credentialing and the local-only processing implied by the 2025 LLM guidance.
4. Skip eICU. Use Xie et al. only as a reference for definitions and baselines.

## 7. Next steps that need the team's OK
- [ ] **Approve download** of the two open demos from PhysioNet:
  - `mimic-iv-demo` v2.2: 15.4 MB ZIP / 15.5 MB
  - `mimic-iv-ed-demo` v2.2: 95.5 KB ZIP / 111.8 KB
  - Decide the storage location (e.g. a git-ignored `data/raw/`).
  - Record the ODbL attribution in the README.
- [ ] **Decide on Synthea:**
  - Install JDK 17+.
  - Download the Synthea jar or clone the repo (Apache-2.0).
  - Generate N patients with `exporter.csv.export = true`.
  - Choose a SNOMED→ICD-10 mapping approach, which may need a UMLS account (UNVERIFIED).
- [ ] **Full MIMIC (optional, about 2+ weeks lead time), per team member:**
  - Create a PhysioNet account.
  - Complete CITI "Data or Specimens Only Research" (MIT Affiliates, free) and upload the report.
  - Apply for credentialing, with a reference (likely the course instructor, UNVERIFIED requirement).
  - Sign the DUAs for **both** MIMIC-IV and MIMIC-IV-ED.
- [ ] **If full MIMIC is approved:**
  - Agree a written rule that credentialed data is processed **locally only**.
  - No cloud LLM or chat assistant, including AI coding agents, may see rows unless the 2025 PhysioNet conditions (zero retention, no training, no human review) are verified for that service.
  - Confirm with the instructor that coursework use fits DUA clause 6 ("lawful scientific research").
- [ ] Confirm the T1 assumption `triage_time := edstays.intime` and the `admission_type` → elective/unplanned mapping before any MIMIC-based results are reported.
