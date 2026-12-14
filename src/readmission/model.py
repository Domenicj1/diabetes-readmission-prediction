"""Design matrices, models, tuning, and evaluation helpers."""

import re

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .split import K, SEED


def _safe(level):
    """LightGBM rejects [ ] { } , : " in feature names, e.g. the age band "[70-80)"."""
    return re.sub(r'[\[\]{},:"()]', "", level).replace("-", "to") if re.search(r'[\[\]{},:"()]', level) else level


class Design:
    """Dummy-code the qualitative predictors, with levels learned from the training set.

    The baseline level of each qualitative predictor is the first one alphabetically.
    ``var_of`` maps each design column back to its original predictor.
    """

    def __init__(self, train, predictors):
        self.quant = [c for c in predictors if pd.api.types.is_numeric_dtype(train[c])]
        self.qual = [c for c in predictors if c not in self.quant]
        self.levels = {v: sorted(train[v].astype(str).unique()) for v in self.qual}
        self.var_of = {q: q for q in self.quant}
        for v in self.qual:
            for lv in self.levels[v][1:]:
                self.var_of[f"{v}_{_safe(lv)}"] = v
        self.columns = list(self.var_of)

    def __call__(self, data):
        parts = [data[self.quant].astype(float)]
        for v in self.qual:
            s = data[v].astype(str)
            parts.append(
                pd.DataFrame({f"{v}_{_safe(lv)}": (s == lv).astype(float) for lv in self.levels[v][1:]}, index=data.index)
            )
        return pd.concat(parts, axis=1)[self.columns]


def logistic(lam=0.0, l1_ratio=0.5):
    """Standardized logistic regression. ``lam`` = 0 is unpenalized; otherwise elastic net with penalty ``lam``.

    ``l1_ratio`` = 1 is the lasso and 0 is ridge. Uses scikit-learn's ``alpha`` (= 1/C, scikit-learn >= 1.10).
    """
    if lam == 0:
        clf = LogisticRegression(alpha=0.0, max_iter=5000)
    else:
        clf = LogisticRegression(alpha=lam, l1_ratio=l1_ratio, solver="saga", max_iter=5000, tol=1e-3)
    return make_pipeline(StandardScaler(), clf)


def lightgbm(n_estimators, learning_rate=0.05, num_leaves=8, min_child_samples=10):
    """LightGBM classifier. Single-threaded, because CV runs the folds in parallel."""
    return LGBMClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
        min_child_samples=min_child_samples, random_state=SEED, verbose=-1, n_jobs=1,
    )


def cv_errors(model, X, y, folds):
    """Validation error rate on each fold."""
    return 1 - cross_val_score(model, X, y, cv=folds, scoring="accuracy", n_jobs=-1)


def tune(make_model, grid, X, y, folds):
    """CV error and its standard error for each value in ``grid``, plus the 1-SE choice.

    The one-standard-error rule (ISLP 6.1.3) picks the first (simplest) value in ``grid``
    whose CV error is within one SE of the minimum.
    """
    errs = pd.DataFrame({v: cv_errors(make_model(v), X, y, folds) for v in grid})
    path = pd.DataFrame({"cv_error": errs.mean(), "se": errs.std(ddof=1) / np.sqrt(K)})
    best = path["cv_error"].idxmin()
    cutoff = path.loc[best, "cv_error"] + path.loc[best, "se"]
    chosen = next(v for v in grid if path.loc[v, "cv_error"] <= cutoff)
    return path, chosen


def test_metrics(y, prob, cutoff=0.5):
    pred = (prob >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "AUC": roc_auc_score(y, prob),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def baseline_metrics(y_train, y_test):
    """Always predict the most common training class."""
    majority = int(round(np.mean(y_train)))
    m = test_metrics(y_test, np.full(len(y_test), float(majority)))
    m["AUC"] = 0.5
    m["precision"] = np.nan
    return m


def grouped_importance(model, X, y, var_of, n_repeats=5):
    """Permutation importance (drop in accuracy), with each predictor's dummy columns summed."""
    perm = permutation_importance(model, X, y, scoring="accuracy", n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
    col = pd.Series(perm.importances_mean, index=X.columns)
    return col.groupby(lambda c: var_of[c]).sum().sort_values(ascending=False)
