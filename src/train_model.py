"""
Train, tune and honestly evaluate late-payment models.

Evaluation design (the important part)
  * TIME-BASED split: models are trained on terms 1-5 and tested ONCE on term 6,
    the most recent term, exactly as they would be used in real life (predict the
    future from the past).
  * Hyper-parameters are tuned with WALK-FORWARD cross-validation inside terms
    1-5 (train on earlier terms, validate on the next).  The test term is never
    used for tuning, threshold selection or model selection.
  * Class imbalance (about 16% late) is handled INSIDE training only
    (class weights, or oversampling inside fit()).
  * The decision threshold is chosen from out-of-fold validation predictions,
    then frozen before the test term is touched.
  * The final model is selected by cross-validated PR-AUC, not by test score.

Run:  python src/train_model.py
"""
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from config import DATA_CLEAN, MODELS, REPORTS, FIGURES, ROOT, SEED, ensure_dirs
from features import CATEGORICAL, NUMERIC, TARGET, build_model_table
from modeling import (OversampledClassifier, best_f1_threshold, bootstrap_ci,
                      build_preprocessor, evaluate, walk_forward_folds)

warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "font.size": 10})
NAVY, BLUE, LIGHT, GREY = "#1F2A44", "#4C78B5", "#B8C4DA", "#8A8F98"
FEATURES = NUMERIC + CATEGORICAL


def candidates():
    """name -> (pipeline, parameter grid)."""
    def pipe(clf):
        return Pipeline([("pre", build_preprocessor()), ("clf", clf)])

    return {
        "Baseline (predict prevalence)": (pipe(DummyClassifier(strategy="prior")), {}),
        "Logistic Regression (class weights)": (
            pipe(LogisticRegression(max_iter=3000, class_weight="balanced")),
            {"clf__C": [0.0003, 0.001, 0.01, 0.1, 1.0]}),
        "Logistic Regression (oversampled)": (
            pipe(OversampledClassifier(LogisticRegression(max_iter=3000), random_state=SEED)),
            {"clf__estimator__C": [0.0003, 0.001, 0.01, 0.1, 1.0]}),
        "Random Forest": (
            pipe(RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                        random_state=SEED, n_jobs=-1)),
            {"clf__max_depth": [3, 6, 12], "clf__min_samples_leaf": [60, 150, 300]}),
        "Gradient Boosting": (
            pipe(HistGradientBoostingClassifier(max_iter=150, class_weight="balanced",
                                                random_state=SEED)),
            {"clf__learning_rate": [0.02, 0.05], "clf__max_leaf_nodes": [4, 8],
             "clf__l2_regularization": [5.0, 30.0]}),
    }


def oof_predictions(estimator, X, y, folds):
    """Out-of-fold validation probabilities from the walk-forward folds."""
    idx, scores = [], []
    for tr, va in folds:
        m = clone(estimator).fit(X.iloc[tr], y[tr])
        scores.append(m.predict_proba(X.iloc[va])[:, 1])
        idx.append(va)
    idx = np.concatenate(idx)
    return idx, np.concatenate(scores)


def main():
    ensure_dirs()
    df = build_model_table()
    dev = df[df.term_index <= 5].reset_index(drop=True)
    test = df[df.term_index == 6].reset_index(drop=True)
    X_dev, y_dev = dev[FEATURES], dev[TARGET].to_numpy()
    X_test, y_test = test[FEATURES], test[TARGET].to_numpy()
    folds = walk_forward_folds(dev.term_index)
    print(f"development: {len(dev):,} invoices (terms 1-5) | test: {len(test):,} invoices "
          f"(term 6) | late rate dev {y_dev.mean():.3f}, test {y_test.mean():.3f}")

    results, fitted, thresholds, test_scores = [], {}, {}, {}
    for name, (pipe, grid) in candidates().items():
        print(f"\n--- {name}")
        if grid:
            gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=folds,
                              n_jobs=1, refit=True)
            gs.fit(X_dev, y_dev)
            best, cv_pr, params = gs.best_estimator_, gs.best_score_, gs.best_params_
        else:
            best, cv_pr, params = pipe.fit(X_dev, y_dev), np.nan, {}
        # threshold chosen from out-of-fold validation predictions only
        idx, oof = oof_predictions(best, X_dev, y_dev, folds)
        thr = best_f1_threshold(y_dev[idx], oof) if grid else float(y_dev.mean())
        scores = best.predict_proba(X_test)[:, 1]          # test term used ONCE, here
        m = evaluate(y_test, scores, thr)
        results.append({"model": name, "cv_pr_auc": cv_pr,
                        "cv_roc_auc": roc_auc_score(y_dev[idx], oof) if grid else 0.5,
                        **{f"test_{k}": v for k, v in m.items()}, "best_params": json.dumps(params)})
        fitted[name], thresholds[name], test_scores[name] = best, thr, scores
        print(f"best params {params} | CV PR-AUC {cv_pr:.3f} | test ROC-AUC {m['roc_auc']:.3f} "
              f"PR-AUC {m['pr_auc']:.3f} | P {m['precision']:.2f} R {m['recall']:.2f} F1 {m['f1']:.2f}")

    res = pd.DataFrame(results)
    # Final model = best CROSS-VALIDATED PR-AUC (never chosen using the test term)
    final_name = res.loc[res.cv_pr_auc.idxmax(), "model"]
    final, thr, scores = fitted[final_name], thresholds[final_name], test_scores[final_name]
    print(f"\nSelected by cross-validation: {final_name}")

    ci_roc = bootstrap_ci(y_test, scores, roc_auc_score)
    ci_pr = bootstrap_ci(y_test, scores, average_precision_score)
    final_metrics = evaluate(y_test, scores, thr)
    final_metrics.update({"model": final_name, "roc_auc_ci95": ci_roc, "pr_auc_ci95": ci_pr,
                          "n_test": int(len(y_test)), "n_dev": int(len(y_dev))})

    # Ceiling: with the TRUE simulation probabilities (which a real model never sees)
    truth = pd.read_csv(ROOT / "data" / "ground_truth" / "invoice_truth.csv")
    p_true = test[["invoice_id"]].merge(truth, on="invoice_id", how="left").p_late.to_numpy()
    final_metrics["oracle_roc_auc"] = float(roc_auc_score(y_test, p_true))
    final_metrics["oracle_pr_auc"] = float(average_precision_score(y_test, p_true))

    res["test_roc_auc_lo"], res["test_roc_auc_hi"] = zip(*[
        bootstrap_ci(y_test, test_scores[m], roc_auc_score) for m in res.model])
    res["test_pr_auc_lo"], res["test_pr_auc_hi"] = zip(*[
        bootstrap_ci(y_test, test_scores[m], average_precision_score) for m in res.model])
    res.round(4).to_csv(REPORTS / "model_comparison.csv", index=False)
    (REPORTS / "final_model_metrics.json").write_text(json.dumps(final_metrics, indent=2, default=float))

    # ---- save the model + a model card
    joblib.dump(final, MODELS / "late_payment_model.joblib")
    card = {"model": final_name, "decision_threshold": thr, "features": FEATURES,
            "target": TARGET, "trained_on_terms": "1-5", "tested_on_term": 6,
            "sklearn_version": sklearn.__version__, "data": "SYNTHETIC",
            "intended_use": "Rank invoices by risk of late payment to prioritise reminders.",
            "not_for": "Denying services or any automated decision about a student."}
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2))

    # ---- scored test-term invoices (for the dashboard / Excel report)
    out = test[["invoice_id", "student_id", "school_id"]].copy()
    out["risk_score"] = scores
    out["risk_rank_pct"] = pd.Series(scores).rank(ascending=False, pct=True).to_numpy()
    out["flagged_high_risk"] = (scores >= thr).astype(int)
    out["actually_late"] = y_test
    out.sort_values("risk_score", ascending=False).to_csv(REPORTS / "test_term_scored_invoices.csv", index=False)

    make_figures(res, final_name, final, thr, X_dev, y_dev, X_test, y_test, scores, test_scores,
                 final_metrics)
    print("\nFinal model test metrics:")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in final_metrics.items()}, indent=2, default=str))


def make_figures(res, final_name, final, thr, X_dev, y_dev, X_test, y_test, scores, test_scores, fm):
    # 1. ROC and PR curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    palette = {"Baseline (predict prevalence)": GREY, "Logistic Regression (class weights)": BLUE,
               final_name: NAVY}
    for name in res.model:
        if name not in palette or name.startswith("Baseline"):
            continue                                   # baseline = dotted reference lines
        s = test_scores[name]
        fpr, tpr, _ = roc_curve(y_test, s)
        pr, rc, _ = precision_recall_curve(y_test, s)
        lw = 2.2 if name == final_name else 1.4
        ax[0].plot(fpr, tpr, color=palette[name], lw=lw, label=f"{name} (AUC {roc_auc_score(y_test, s):.2f})")
        ax[1].plot(rc, pr, color=palette[name], lw=lw,
                   label=f"{name} (AP {average_precision_score(y_test, s):.2f})")
    ax[0].plot([0, 1], [0, 1], ls=":", color=GREY)
    ax[0].set(title="ROC curve (test term)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y_test.mean(), ls=":", color=GREY)
    ax[1].set(title="Precision-recall curve (test term)", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "roc_pr_curves.png"); plt.close(fig)

    # 2. confusion matrix at the chosen threshold
    cm = np.array([[fm["tn"], fm["fp"]], [fm["fn"], fm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Predicted\non time", "Predicted\nlate"])
    ax.set_yticks([0, 1], ["Actually\non time", "Actually\nlate"])
    ax.set_title(f"Confusion matrix (threshold {thr:.2f})")
    fig.tight_layout(); fig.savefig(FIGURES / "confusion_matrix.png"); plt.close(fig)

    # 3. gains chart: how many late invoices do we find by contacting the top X%?
    order = np.argsort(-scores)
    gains = np.cumsum(y_test[order]) / y_test.sum()
    x = np.arange(1, len(y_test) + 1) / len(y_test)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(x, gains, color=NAVY, lw=2, label="Model")
    ax.plot([0, 1], [0, 1], ls=":", color=GREY, label="Random contact")
    ax.axvline(0.2, color=LIGHT, lw=1)
    ax.set(xlabel="Share of invoices contacted (highest risk first)",
           ylabel="Share of late invoices reached", title="Cumulative gains (test term)")
    ax.text(0.22, 0.12, f"Top 20% reaches {fm['top20_recall_in_top']:.0%}\nof late invoices "
            f"(lift {fm['top20_lift']:.1f}x)", fontsize=9)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIGURES / "gains_chart.png"); plt.close(fig)

    # 4. calibration
    frac, mean_pred = calibration_curve(y_test, scores, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], ls=":", color=GREY, label="Perfectly calibrated")
    ax.plot(mean_pred, frac, marker="o", color=NAVY, label=final_name)
    ax.set(xlabel="Mean predicted score", ylabel="Observed late rate", title="Calibration (test term)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "calibration.png"); plt.close(fig)

    # 5. permutation importance on ORIGINAL features (grouped, not one-hot columns)
    pi = permutation_importance(final, X_test, y_test, scoring="average_precision",
                                n_repeats=15, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": X_test.columns, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance")
    imp.sort_values("importance", ascending=False).round(5).to_csv(REPORTS / "permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(imp.feature, imp.importance, xerr=imp["std"], color=BLUE, ecolor=GREY)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set(xlabel="Drop in PR-AUC when the feature is shuffled", title="What the model relies on")
    fig.tight_layout(); fig.savefig(FIGURES / "permutation_importance.png"); plt.close(fig)

    # 6. model comparison with 95% bootstrap intervals
    r = res.sort_values("test_pr_auc")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    err = np.vstack([r.test_pr_auc - r.test_pr_auc_lo, r.test_pr_auc_hi - r.test_pr_auc])
    ax.barh(r.model, r.test_pr_auc, xerr=err, color=[NAVY if m == final_name else LIGHT for m in r.model],
            ecolor=GREY)
    ax.axvline(y_test.mean(), ls=":", color=GREY)
    ax.text(y_test.mean() + 0.003, -0.45, "prevalence", fontsize=8, color=GREY)
    ax.set(xlabel="Test-term PR-AUC (95% bootstrap interval)", title="Model comparison")
    fig.tight_layout(); fig.savefig(FIGURES / "model_comparison.png"); plt.close(fig)

    # 7. odds ratios from the (interpretable) logistic regression
    lr = candidates()["Logistic Regression (class weights)"][0]
    lr_best = clone(lr).set_params(clf__C=float(json.loads(
        res.loc[res.model == "Logistic Regression (class weights)", "best_params"].iloc[0])["clf__C"]))
    lr_best.fit(X_dev, y_dev)
    names = lr_best.named_steps["pre"].get_feature_names_out()
    coef = lr_best.named_steps["clf"].coef_[0]
    orr = pd.DataFrame({"feature": names, "odds_ratio_per_1sd_or_category": np.exp(coef)})
    orr["abs_log"] = np.abs(coef)
    orr.sort_values("abs_log", ascending=False).drop(columns="abs_log").round(3).to_csv(
        REPORTS / "logistic_odds_ratios.csv", index=False)


if __name__ == "__main__":
    main()
