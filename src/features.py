"""
Feature engineering for the late-payment model.

GOLDEN RULE: a feature may only use information that is known when the invoice
is ISSUED.  Payment-history features therefore use only EARLIER invoices of the
same student (never the current one).  The same features are also computed in
SQL (sql/views/v_invoice_features.sql); tests/test_pipeline.py checks that both
implementations agree.

Target:  paid_late = 1  if the invoice is fully paid more than 14 days after
         its due date, or is still not fully paid at the extract date.
"""
import numpy as np
import pandas as pd

from config import DATA_CLEAN

NUMERIC = ["amount_due", "term", "prior_invoices_count", "prior_late_count",
           "prior_late_rate", "last_invoice_late", "prior_instalment_count",
           "fee_change_pct", "has_history"]
CATEGORICAL = ["school_tier", "state", "level_group", "preferred_method", "has_sibling"]
TARGET = "paid_late"


def history_features(inv):
    """Leakage-safe behavioural features (pandas version)."""
    df = inv.sort_values(["student_id", "term_index"]).copy()
    g = df.groupby("student_id")
    df["prior_invoices_count"] = g.cumcount()
    df["prior_late_count"] = g["paid_late"].cumsum() - df["paid_late"]
    df["prior_instalment_count"] = g["paid_in_instalments"].cumsum() - df["paid_in_instalments"]
    df["last_invoice_late"] = g["paid_late"].shift(1)
    df["fee_change_pct"] = df["amount_due"] / g["amount_due"].shift(1) - 1
    return df


def build_model_table():
    inv = pd.read_csv(DATA_CLEAN / "clean_invoices.csv")
    stu = pd.read_csv(DATA_CLEAN / "clean_students.csv")
    sch = pd.read_csv(DATA_CLEAN / "clean_schools.csv")

    df = history_features(inv)
    # Students with no earlier invoice have no history: say so explicitly with a flag
    # instead of pretending their history is "0 late of 0".
    df["has_history"] = (df.prior_invoices_count > 0).astype(int)
    df["prior_late_rate"] = np.where(df.prior_invoices_count > 0,
                                     df.prior_late_count / df.prior_invoices_count.replace(0, np.nan), 0.0)
    df["last_invoice_late"] = df.last_invoice_late.fillna(0)
    df["fee_change_pct"] = df.fee_change_pct.fillna(0.0)

    df = df.merge(stu[["student_id", "has_sibling", "preferred_method"]], on="student_id", how="left")
    df = df.merge(sch[["school_id", "tier", "state"]].rename(columns={"tier": "school_tier"}),
                  on="school_id", how="left")

    # Only invoices with a trustworthy label are used for modelling.
    keep = df[df.label_reliable == 1].copy()
    cols = (["invoice_id", "student_id", "school_id", "term_index"] + NUMERIC + CATEGORICAL + [TARGET])
    return keep[cols].sort_values(["term_index", "invoice_id"]).reset_index(drop=True)


if __name__ == "__main__":
    t = build_model_table()
    print(t.shape)
    print(t.groupby("term_index")[TARGET].agg(["count", "mean"]).round(3))
    print(t.head(3).T)
