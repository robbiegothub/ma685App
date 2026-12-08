"""Reference ranges, units and display names for labs and vitals (contract units, adults).

Used by the feature builder (abnormal flags when a lab row has no ref_low/ref_high) and by the decision
support text ("WBC elevated (15.2 x10^3/uL)"). ASSUMPTION: generic adult ranges; a site's own ranges travel
with each lab row (ref_low/ref_high) and take precedence in the feature builder.
"""
from __future__ import annotations

# code -> (low, high) in contract units
LAB_REF = {
    "wbc": (4.0, 11.0), "hgb": (12.0, 17.5), "plt": (150, 400), "sodium": (135, 145),
    "potassium": (3.5, 5.1), "bicarbonate": (22, 29), "bun": (7, 20), "creatinine": (0.6, 1.3),
    "glucose": (70, 140), "lactate": (0.5, 2.0), "troponin": (0, 14), "albumin": (3.5, 5.0),
    # round 2
    "bnp": (0, 100), "d_dimer": (0, 500), "lipase": (13, 60), "bilirubin": (0.1, 1.2), "inr": (0.8, 1.2),
}
LAB_UNITS = {
    "wbc": "x10^3/uL", "hgb": "g/dL", "plt": "x10^3/uL", "sodium": "mmol/L", "potassium": "mmol/L",
    "bicarbonate": "mmol/L", "bun": "mg/dL", "creatinine": "mg/dL", "glucose": "mg/dL", "lactate": "mmol/L",
    "troponin": "ng/L", "albumin": "g/dL", "bnp": "pg/mL", "d_dimer": "ng/mL FEU", "lipase": "U/L",
    "bilirubin": "mg/dL", "inr": "",
}
LAB_DISPLAY = {
    "wbc": "WBC", "hgb": "Hemoglobin", "plt": "Platelets", "sodium": "Sodium", "potassium": "Potassium",
    "bicarbonate": "Bicarbonate", "bun": "BUN", "creatinine": "Creatinine", "glucose": "Glucose",
    "lactate": "Lactate", "troponin": "Troponin", "albumin": "Albumin", "bnp": "BNP", "d_dimer": "D-dimer",
    "lipase": "Lipase", "bilirubin": "Bilirubin", "inr": "INR",
}

VITAL_REF = {"hr": (50, 100), "sbp": (90, 160), "dbp": (50, 100), "rr": (10, 22), "spo2": (92, 100),
             "temp": (36.0, 38.0), "pain": (0, 6),
             # weight: plausible adult band; outside it is flagged (very low / very high body weight)
             "weight": (40, 150)}
VITAL_UNITS = {"hr": "/min", "sbp": "mmHg", "dbp": "mmHg", "rr": "/min", "spo2": "%", "temp": "degC",
               "pain": "/10", "weight": "kg"}
VITAL_DISPLAY = {"hr": "Heart rate", "sbp": "Systolic BP", "dbp": "Diastolic BP", "rr": "Respiratory rate",
                 "spo2": "Oxygen saturation", "temp": "Temperature", "pain": "Pain score", "weight": "Weight"}
