"""Reusable modelling building blocks (kept separate so scripts stay readable)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC


def build_preprocessor():
    """Numeric: median-impute + standardise.  Categorical: one-hot (unseen -> all zeros)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def random_oversample(X, y, random_state=0):
    """Duplicate randomly-chosen minority rows until both classes are the same size."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y)
    minority = 1 if y.sum() < len(y) - y.sum() else 0
    idx_min = np.flatnonzero(y == minority)
    idx_maj = np.flatnonzero(y != minority)
    extra = rng.choice(idx_min, size=len(idx_maj) - len(idx_min), replace=True)
    idx = np.concatenate([idx_maj, idx_min, extra])
    rng.shuffle(idx)
    if hasattr(X, "iloc"):                       # DataFrame
        return X.iloc[idx].reset_index(drop=True), y[idx]
    return X[idx], y[idx]                        # numpy array (inside a Pipeline)


class OversampledClassifier(ClassifierMixin, BaseEstimator):
    """Wrap any classifier so that random oversampling happens INSIDE fit().

    Because fit() only ever sees the training portion handed to it by
    cross-validation, the validation rows are never duplicated into training.
    This is the correct way to combine oversampling with cross-validation (the
    imbalanced-learn library offers the same idea as an `imblearn.Pipeline`).
    """

    def __init__(self, estimator=None, random_state=0):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        Xr, yr = random_oversample(X, y, self.random_state)
        self.estimator_ = clone(self.estimator).fit(Xr, yr)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


def walk_forward_folds(term_index, first_val_term=3, last_val_term=5):
    """Train on all earlier terms, validate on the next one (never the reverse)."""
    t = np.asarray(term_index)
    return [(np.flatnonzero(t < v), np.flatnonzero(t == v))
            for v in range(first_val_term, last_val_term + 1)]


def best_f1_threshold(y_true, scores):
    """Threshold that maximises F1 over a grid of candidate cut-offs."""
    grid = np.unique(np.quantile(scores, np.linspace(0.50, 0.995, 200)))
    f1s = [f1_score(y_true, scores >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def lift_stats(y_true, scores, top_frac=0.2):
    """Share of all late invoices found in the top-scored `top_frac` of invoices."""
    y_true = np.asarray(y_true)
    n_top = int(round(len(y_true) * top_frac))
    order = np.argsort(-np.asarray(scores))[:n_top]
    captured = y_true[order].sum()
    return {"top_frac": top_frac,
            "recall_in_top": float(captured / y_true.sum()),
            "precision_in_top": float(captured / n_top),
            "lift": float((captured / n_top) / y_true.mean())}


def evaluate(y_true, scores, threshold):
    """All headline metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    out = {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "brier": brier_score_loss(y_true, np.clip(scores, 0, 1)),
        "threshold": threshold, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "prevalence": float(y_true.mean()),
    }
    out.update({f"top20_{k}": v for k, v in lift_stats(y_true, scores).items() if k != "top_frac"})
    return out


def bootstrap_ci(y_true, scores, metric, n=500, seed=0):
    """95% percentile bootstrap interval for a ranking metric."""
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].min() == y_true[i].max():
            continue
        vals.append(metric(y_true[i], scores[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
