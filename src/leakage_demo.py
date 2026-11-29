"""
Demonstration: oversampling BEFORE the train/test split inflates results.

Random oversampling duplicates minority-class rows.  If you oversample the whole
dataset first and split afterwards, the duplicates land on BOTH sides of the
split, so the test set contains exact copies of rows the model trained on.  The
model then "predicts" them by memory and every metric looks excellent.

We train the SAME model on the SAME data three ways:
  1. No resampling (baseline)
  2. WRONG:   oversample everything, then split
  3. CORRECT: split first, oversample only the training part

Run:  python src/leakage_demo.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import FIGURES, REPORTS, SEED, ensure_dirs
from features import CATEGORICAL, NUMERIC, TARGET, build_model_table
from modeling import build_preprocessor, evaluate, random_oversample


def fit_and_score(X_tr, y_tr, X_te, y_te):
    model = Pipeline([("pre", build_preprocessor()),
                      ("rf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))])
    model.fit(X_tr, y_tr)
    scores = model.predict_proba(X_te)[:, 1]
    return evaluate(y_te, scores, threshold=0.5)


def main():
    ensure_dirs()
    df = build_model_table()
    df = df[df.term_index <= 5].reset_index(drop=True)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET].to_numpy()
    rows = {}

    # 1. baseline
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    rows["1. No resampling (baseline)"] = fit_and_score(X_tr, y_tr, X_te, y_te)

    # 2. WRONG: oversample first, split after
    X_o, y_o = random_oversample(X, y, random_state=SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X_o, y_o, test_size=0.25, stratify=y_o, random_state=SEED)
    # how many test rows are exact copies of training rows?
    key = lambda d: d.astype(str).agg("|".join, axis=1)
    overlap = key(X_te).isin(set(key(X_tr))).mean()
    rows["2. WRONG: oversample, then split"] = fit_and_score(X_tr, y_tr, X_te, y_te)

    # 3. CORRECT: split first, oversample the training part only
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    X_tr_o, y_tr_o = random_oversample(X_tr, y_tr, random_state=SEED)
    rows["3. CORRECT: split, then oversample train"] = fit_and_score(X_tr_o, y_tr_o, X_te, y_te)

    res = pd.DataFrame(rows).T[["roc_auc", "pr_auc", "precision", "recall", "f1"]].round(3)
    res.to_csv(REPORTS / "leakage_demo.csv")
    print(res.to_string())
    print(f"\nIn the WRONG setup, {overlap:.0%} of test rows are exact copies of training rows.")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    res[["recall", "precision", "pr_auc"]].plot.bar(ax=ax, rot=12, width=0.75,
                                                    color=["#1F2A44", "#5B7DB1", "#B8C4DA"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Same model, same data: only the order of oversampling and splitting differs")
    ax.set_xlabel("")
    ax.legend(loc="upper left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "leakage_demo.png", dpi=150)
    (REPORTS / "leakage_overlap.txt").write_text(f"{overlap:.4f}\n")


if __name__ == "__main__":
    main()
