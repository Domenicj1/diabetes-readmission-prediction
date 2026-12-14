"""Load and clean the UCI Diabetes 130-US Hospitals (1999-2008) dataset.

The raw data has one row per hospital encounter. ``patient_nbr`` identifies the
patient, so one patient can have several rows. It is kept on the cleaned frame
for grouping the split, and is never used as a predictor.
"""

from pathlib import Path

import pandas as pd

DATASET_ID = 296
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_CSV = DATA_DIR / "diabetes_raw.csv"
PATIENT_IDS_CSV = DATA_DIR / "patient_ids.csv"

OUTCOME = "readmitted_any"
PATIENT = "patient_nbr"
ENCOUNTER = "encounter_id"

MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]
# weight is 97% missing; examide and citoglipton have a single value
DROP_COLUMNS = ["readmitted", "weight", "examide", "citoglipton"]
# discharge_disposition_id codes for patients who died (they cannot be readmitted)
DIED = ["11", "19", "20"]
MIN_CATEGORY = 100


def load_raw(use_cache=True):
    """Return the raw encounters with ``encounter_id`` and ``patient_nbr`` attached.

    The first call downloads the data from UCI with ``ucimlrepo`` and caches it to
    ``data/diabetes_raw.csv``. The cached file has the features and target only, so the
    IDs come from ``data/patient_ids.csv``, which is in the same row order as UCI's
    ``diabetic_data.csv``.
    """
    if use_cache and RAW_CSV.exists():
        df = pd.read_csv(RAW_CSV, low_memory=False)
    else:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=DATASET_ID)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(RAW_CSV, index=False)

    ids = pd.read_csv(PATIENT_IDS_CSV)
    if len(ids) != len(df):
        raise ValueError(f"patient_ids.csv has {len(ids)} rows but the raw data has {len(df)}")
    return pd.concat([ids, df], axis=1)


def icd9_group(code):
    """Collapse an ICD-9 diagnosis code into a body-system group (as in Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    x = float(code)
    if 390 <= x < 460 or int(x) == 785:
        return "Circulatory"
    if 460 <= x < 520 or int(x) == 786:
        return "Respiratory"
    if 520 <= x < 580 or int(x) == 787:
        return "Digestive"
    if int(x) == 250:
        return "Diabetes"
    if 800 <= x < 1000:
        return "Injury"
    if 710 <= x < 740:
        return "Musculoskeletal"
    if 580 <= x < 630 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x < 240:
        return "Neoplasms"
    return "Other"


def _lump_rare(s, min_n=MIN_CATEGORY):
    """Merge categories with fewer than ``min_n`` rows into "Other"."""
    counts = s.value_counts()
    s = s.where(~s.isin(counts[counts < min_n].index), "Other")
    if 0 < (s == "Other").sum() < min_n:  # still too small: fold into the most common category
        s = s.replace("Other", counts.index[0])
    return s


def clean(raw):
    """Return the cleaned encounters with the binary outcome ``readmitted_any``.

    The row index is kept from the raw data so splits are reproducible.
    """
    df = raw.copy()
    df[OUTCOME] = (df["readmitted"] != "NO").astype(int)
    df = df.drop(columns=DROP_COLUMNS)

    # "not tested" is information, not missing data
    for c in ["max_glu_serum", "A1Cresult"]:
        df[c] = df[c].fillna("Not tested")
    for c in ["race", "payer_code", "medical_specialty"]:
        df[c] = df[c].fillna("Missing")
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].apply(icd9_group)
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[c] = df[c].astype(str)

    df = df[~df["discharge_disposition_id"].isin(DIED)]
    df["discharge_disposition_id"] = df["discharge_disposition_id"].replace({"13": "Hospice", "14": "Hospice"})

    # medications: keep Up/Down/Steady/No where every level is common, else collapse to Yes/No
    for c in MED_COLS:
        if df[c].value_counts().min() < MIN_CATEGORY:
            df[c] = df[c].where(df[c] == "No", "Yes")
    rare_meds = [c for c in MED_COLS if (df[c] != "No").sum() < MIN_CATEGORY]
    df = df.drop(columns=rare_meds)

    for c in df.columns:
        if c not in (ENCOUNTER, PATIENT) and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = _lump_rare(df[c])
    return df.dropna()


def load_clean():
    """Shortcut for ``clean(load_raw())``."""
    return clean(load_raw())


def predictors(df):
    """Every column except the IDs and the outcome."""
    return [c for c in df.columns if c not in (ENCOUNTER, PATIENT, OUTCOME)]
