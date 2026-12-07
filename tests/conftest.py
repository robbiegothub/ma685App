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
