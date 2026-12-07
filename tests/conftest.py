"""Hand-built mini world with known timestamps, for exact leakage tests."""
import pandas as pd
import pytest

from ma685.contract.schemas import coerce, empty_table, validate_tables
from ma685.contract.spec import TABLES

T = pd.Timestamp


def _table(name, rows):
    if not rows:
        return empty_table(name)
    return coerce(name, pd.DataFrame(rows))


def _patient(pid, birth, **kw):
    d = dict(patient_id=pid, birth_date=T(birth), sex="female", race="white", ethnicity="not_hispanic",
             language="english", insurance="medicare", marital_status="married", death_time=pd.NaT)
    d.update(kw)
    return d


def _enc(eid, pid, etype, start, end, **kw):
    d = dict(encounter_id=eid, patient_id=pid, encounter_type=etype, start_time=T(start),
             end_time=T(end) if end else pd.NaT, triage_time=pd.NaT, acuity=None, chief_complaint=None,
             ed_disposition=None, admission_type=None, discharge_disposition=None, linked_ed_encounter_id=None)
    d.update(kw)
    return d


def _lab(pid, eid, code, value, result, context="triage", order=None, collect=None):
    return dict(patient_id=pid, encounter_id=eid, lab_code=code, loinc=None, value=value, unit="x",
                ref_low=None, ref_high=None, abnormal_flag=None, lab_context=context,
                order_time=T(order) if order else pd.NaT, collect_time=T(collect) if collect else pd.NaT,
                result_time=T(result) if result else pd.NaT)


def _vital(pid, eid, measure, value, charttime, source="triage"):
    return dict(patient_id=pid, encounter_id=eid, measure=measure, value=value, unit="x", source=source,
                charttime=T(charttime))


@pytest.fixture
def mini_world():
    patients = [_patient("p1", "1950-05-01"), _patient("p2", "1980-01-01", sex="male")]
    encounters = [
        _enc("e0", "p1", "inpatient", "2022-01-01 08:00", "2022-01-05 12:00", admission_type="emergency",
             discharge_disposition="home"),
        # index ED visit: triage 10:10 -> cutoff 11:10
        _enc("e1", "p1", "ed", "2022-03-01 10:00", "2022-03-01 14:30", triage_time=T("2022-03-01 10:10"),
             acuity=2, chief_complaint="dyspnea", ed_disposition="admitted"),
        _enc("e2", "p1", "inpatient", "2022-03-01 15:00", "2022-03-06 11:00", admission_type="emergency",
             discharge_disposition="home", linked_ed_encounter_id="e1"),
        _enc("e3", "p1", "inpatient", "2022-03-20 09:00", "2022-03-25 10:00", admission_type="emergency",
             discharge_disposition="home"),
        _enc("e4", "p1", "outpatient", "2022-06-01 09:00", "2022-06-01 09:30"),
        _enc("e5", "p2", "ed", "2022-02-01 20:00", "2022-02-01 23:00", triage_time=T("2022-02-01 20:15"),
             acuity=4, chief_complaint="fever", ed_disposition="discharged"),
        _enc("e6", "p2", "inpatient", "2022-04-01 09:00", "2022-04-03 09:00", admission_type="elective",
             discharge_disposition="home"),
        _enc("e7", "p2", "inpatient", "2022-04-20 09:00", "2022-04-22 09:00", admission_type="elective",
             discharge_disposition="home"),
    ]
    labs = [
        _lab("p1", "e1", "lactate", 2.5, "2022-03-01 10:40"),                       # visible
        _lab("p1", "e1", "troponin", 50.0, "2022-03-01 11:10"),                     # tie -> hidden
        _lab("p1", "e1", "lactate", 9.9, "2022-03-01 13:00", context="ordered",
             order="2022-03-01 11:00"),                                             # ordered before, resulted after -> hidden
        _lab("p1", "e1", "creatinine", 1.0, None),                                  # no result_time -> hidden
        _lab("p1", "e0", "creatinine", 2.1, "2022-01-04 06:00", context="ordered"),   # prior value
        _lab("p1", "e2", "sodium", 128.0, "2022-03-05 06:00", context="ordered"),     # index-stay lab (readmit)
        _lab("p2", "e5", "lactate", 1.0, "2022-02-01 20:40"),
    ]
    vitals = [
        _vital("p1", "e1", "hr", 120, "2022-03-01 10:10"),
        _vital("p1", "e1", "hr", 150, "2022-03-01 12:00", source="repeat"),  # after cutoff
        _vital("p2", "e5", "hr", 80, "2022-02-01 20:15"),
    ]
    diagnoses = [
        dict(patient_id="p1", encounter_id="e0", icd_code="I509", icd_version=10, seq_num=1, recorded_time=pd.NaT,
             dx_role="final_principal"),
        # current-visit diagnosis with a suspiciously EARLY timestamp: must still be hidden (denied table)
        dict(patient_id="p1", encounter_id="e1", icd_code="J189", icd_version=10, seq_num=1,
             recorded_time=T("2022-03-01 10:20"), dx_role="final_principal"),
        dict(patient_id="p1", encounter_id="e2", icd_code="N179", icd_version=10, seq_num=1, recorded_time=pd.NaT,
             dx_role="final_principal"),
    ]
    tables = {name: empty_table(name) for name in TABLES}
    tables.update(patients=_table("patients", patients), encounters=_table("encounters", encounters),
                  labs=_table("labs", labs), vitals=_table("vitals", vitals),
                  diagnoses=_table("diagnoses", diagnoses))
    return validate_tables(tables)


def _dx(pid, eid, role, icd, recorded, seq=1, group=None, row_id=None):
    return dict(row_id=row_id, patient_id=pid, encounter_id=eid, dx_role=role, dx_text=None, concept_id=None,
                dx_group=group, icd_code=icd, icd_version=10 if icd else None, seq_num=seq,
                recorded_time=T(recorded) if recorded else pd.NaT)


@pytest.fixture
def dx_world():
    """Hand-built world for dx_check (proposed = initial dx, truth = admission final else ED final)."""
    patients = [_patient("p1", "1950-05-01"), _patient("p2", "1980-01-01", sex="male"),
                _patient("p3", "2010-01-01"), _patient("p4", "1970-01-01")]
    ed = dict(triage_time=None, acuity=3, chief_complaint="dyspnea", ed_disposition="discharged")
    encounters = [
        _enc("e0", "p1", "inpatient", "2022-01-01 08:00", "2022-01-05 12:00", admission_type="emergency",
             discharge_disposition="home"),
        # index: initial dx (pneumonia) at 10:40 -> cutoff; admitted to e2 whose final is heart failure
        _enc("e1", "p1", "ed", "2022-03-01 10:00", "2022-03-01 14:30",
             **{**ed, "triage_time": T("2022-03-01 10:10"), "acuity": 2, "ed_disposition": "admitted"}),
        _enc("e2", "p1", "inpatient", "2022-03-01 15:00", "2022-03-06 11:00", admission_type="emergency",
             discharge_disposition="home", linked_ed_encounter_id="e1"),
        # admitted, but the admission has no final principal -> falls back to the ED final (pancreatitis)
        _enc("e12", "p1", "ed", "2022-05-01 10:00", "2022-05-01 13:00",
             **{**ed, "triage_time": T("2022-05-01 10:05"), "ed_disposition": "admitted"}),
        _enc("e13", "p1", "inpatient", "2022-05-01 14:00", "2022-05-03 10:00", admission_type="emergency",
             discharge_disposition="home", linked_ed_encounter_id="e12"),
        _enc("e5", "p2", "ed", "2022-02-01 20:00", "2022-02-01 23:00",
             **{**ed, "triage_time": T("2022-02-01 20:15"), "chief_complaint": "syncope"}),
        _enc("e6", "p2", "ed", "2022-06-01 20:00", "2022-06-01 23:00", **ed),        # no final dx
        _enc("e7", "p2", "ed", "2022-07-01 20:00", "2022-07-01 23:00", **ed),        # no initial dx
        _enc("e8", "p2", "ed", "2022-08-01 20:00", "2022-08-01 21:00",
             **{**ed, "ed_disposition": "left_without_being_seen"}),
        _enc("e9", "p3", "ed", "2022-02-01 20:00", "2022-02-01 23:00", **ed),        # minor
        _enc("e10", "p4", "ed", "2022-02-01 20:00", "2022-02-01 23:00", **ed),       # initial without time
        _enc("e14", "p4", "ed", "2022-04-01 20:00", "2022-04-01 23:00", **ed),       # initial before arrival
        _enc("e15", "p4", "ed", "2022-05-01 20:00", "2022-05-01 23:00", **ed),       # no final can be mapped
    ]
    labs = [
        _lab("p1", "e1", "wbc", 15.2, "2022-03-01 10:30"),                          # visible
        _lab("p1", "e1", "lactate", 3.1, "2022-03-01 10:40"),                       # AT cutoff -> hidden
        _lab("p1", "e1", "bnp", 900.0, "2022-03-01 11:30", context="ordered",
             order="2022-03-01 10:20"),                                             # ordered before, resulted after
        _lab("p1", "e0", "bnp", 450.0, "2022-01-02 06:00", context="ordered"),        # prior stay
        _lab("p2", "e5", "d_dimer", 2400.0, "2022-02-01 20:25"),
    ]
    vitals = [
        _vital("p1", "e1", "temp", 38.5, "2022-03-01 10:10"),
        _vital("p1", "e1", "temp", 36.6, "2022-03-01 12:00", source="repeat"),      # after cutoff
        _vital("p1", "e1", "weight", 82.0, "2022-03-01 10:10"),
        _vital("p2", "e5", "hr", 112, "2022-02-01 20:15"),
    ]
    diagnoses = [
        _dx("p1", "e0", "final_principal", "I509", None),                                     # prior HF stay
        _dx("p1", None, "problem_list", "J449", "2021-06-01 09:00"),                          # history: COPD
        _dx("p1", None, "problem_list", None, "2021-07-01 09:00", group="chronic_liver_disease"),
        _dx("p1", None, "problem_list", "I269", "2022-03-02 09:00"),                          # after cutoff
        _dx("p1", None, "problem_list", "N390", None),                                        # no time: never
        # index ED visit e1
        _dx("p1", "e1", "initial", "J189", "2022-03-01 10:40"),
        _dx("p1", "e1", "initial", "J449", "2022-03-01 10:45", seq=2),
        _dx("p1", "e1", "final_principal", "J189", "2022-03-01 14:00"),
        _dx("p1", "e1", "final_secondary", "N179", "2022-03-01 10:05"),                       # early stamp
        _dx("p1", "e1", "problem_list", "E119", "2022-03-01 10:01"),                          # attached to e1
        # linked admission e2: its final principal is the truth; a backdated row must stay denied
        _dx("p1", "e2", "final_principal", "I509", "2022-03-06 12:00"),
        _dx("p1", "e2", "problem_list", "K7031", "2022-02-01 09:00"),
        # e12 (admission e13 has no final principal)
        _dx("p1", "e12", "initial", "K850", "2022-05-01 10:30"),
        _dx("p1", "e12", "final_principal", "K859", "2022-05-01 12:30"),
        _dx("p1", "e13", "final_secondary", "E119", "2022-05-03 10:00"),
        _dx("p1", "e13", "final_principal", None, "2022-05-03 10:00"),        # unmappable -> ED final used
        # p2
        _dx("p2", "e5", "initial", "R55", "2022-02-01 20:30"),
        _dx("p2", "e5", "final_principal", "I269", "2022-02-01 22:30"),
        _dx("p2", "e6", "initial", "A419", "2022-06-01 20:30"),
        _dx("p2", "e8", "initial", "R55", "2022-08-01 20:30"),
        _dx("p2", "e8", "final_principal", "R55", "2022-08-01 20:50"),
        _dx("p3", "e9", "initial", "J189", "2022-02-01 20:30"),
        _dx("p3", "e9", "final_principal", "J189", "2022-02-01 22:30"),
        _dx("p4", "e10", "initial", "J189", None),
        _dx("p4", "e10", "final_principal", "J189", "2022-02-01 22:30"),
        _dx("p4", "e14", "initial", "J189", "2022-04-01 19:30"),
        _dx("p4", "e14", "final_principal", "J189", "2022-04-01 22:30"),
        _dx("p4", "e15", "initial", "J189", "2022-05-01 20:30"),
        _dx("p4", "e15", "final_principal", None, "2022-05-01 22:30"),
        _dx("p2", None, "problem_list", "K7031", "2021-01-01 09:00"),          # history: rolls up the hierarchy
    ]
    for i, d in enumerate(diagnoses):
        d["row_id"] = f"dx{i}"
    meds = [
        dict(patient_id="p1", encounter_id=None, drug_name="furosemide", drug_class="diuretic", source="home",
             recorded_time=T("2021-12-01 09:00")),                                    # visible
        dict(patient_id="p1", encounter_id="e1", drug_name="ceftriaxone", drug_class="antibiotic",
             source="administered", recorded_time=T("2022-03-01 11:00")),             # after cutoff
        dict(patient_id="p1", encounter_id="e2", drug_name="furosemide", drug_class="diuretic",
             source="discharge", recorded_time=T("2022-03-06 10:00")),                # admission, future
    ]
    allergies = [
        dict(patient_id="p1", allergen="penicillin", allergen_type="drug", reaction="hives", severity="mild",
             recorded_time=T("2020-01-01 09:00")),
        dict(patient_id="p1", allergen="sulfa", allergen_type="drug", reaction="rash", severity="severe",
             recorded_time=T("2022-03-01 12:00")),                                    # after cutoff
    ]
    complications = [
        dict(patient_id="p1", encounter_id="e0", complication="aki", recorded_time=T("2022-01-03 09:00")),
        dict(patient_id="p1", encounter_id="e2", complication="delirium", recorded_time=T("2022-03-03 09:00")),
    ]
    tables = {name: empty_table(name) for name in TABLES}
    tables.update(patients=_table("patients", patients), encounters=_table("encounters", encounters),
                  labs=_table("labs", labs), vitals=_table("vitals", vitals),
                  diagnoses=_table("diagnoses", diagnoses), medications=_table("medications", meds),
                  allergies=_table("allergies", allergies), complications=_table("complications", complications))
    return validate_tables(tables)
