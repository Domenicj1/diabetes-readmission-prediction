"""Train/test splits and CV folds: by row, by patient, and first encounter only."""

import hashlib

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

from .data import ENCOUNTER, OUTCOME, PATIENT

SEED = 109
TEST_FRACTION = 0.2
K = 5


def row_split(df, seed=SEED):
    """Random split by row. A patient with several encounters can land on both sides."""
    train, test = train_test_split(df, test_size=TEST_FRACTION, random_state=seed, stratify=df[OUTCOME])
    folds = list(StratifiedKFold(n_splits=K, shuffle=True, random_state=seed).split(train, train[OUTCOME]))
    return train, test, folds


def patient_split(df, seed=SEED):
    """Split by patient: all of a patient's encounters go to train or all go to test.

    The CV folds are grouped by patient too, and stratified on the outcome.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=seed)
    tr, te = next(gss.split(df, df[OUTCOME], groups=df[PATIENT]))
    train, test = df.iloc[tr], df.iloc[te]
    folds = list(
        StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=seed).split(
            train, train[OUTCOME], groups=train[PATIENT]
        )
    )
    return train, test, folds


def first_encounters(df):
    """One row per patient: the encounter with the lowest ``encounter_id``."""
    return df.sort_values(ENCOUNTER).drop_duplicates(PATIENT, keep="first").sort_index()


def shared_patients(train, test):
    """Share of test rows whose patient also appears in the training set."""
    return test[PATIENT].isin(set(train[PATIENT])).mean()


def fingerprint(rows):
    """Short hash of a set of row labels, to check two runs used the same rows."""
    return hashlib.md5(str(sorted(rows.tolist())).encode()).hexdigest()[:8]
