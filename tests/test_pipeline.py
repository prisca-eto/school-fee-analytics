"""
Automated checks for the pipeline.  Run from the project root with:

    python -m unittest discover -s tests -v

(Requires `python run_all.py` to have been run once so the data files exist.)
"""
import json
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import DATA_CLEAN, DATA_RAW, DB_PATH, EXTRACT_DATE, LEVELS  # noqa: E402
from clean_data import (norm_level, norm_method, norm_session, norm_term,  # noqa: E402
                        parse_amount, parse_mixed_dates)
from features import build_model_table  # noqa: E402
from modeling import OversampledClassifier, random_oversample, walk_forward_folds  # noqa: E402


class TestParsers(unittest.TestCase):
    def test_dates_three_formats(self):
        s = pd.Series(["2024-09-15", "15/09/2024", "Sep 15, 2024", "garbage", None])
        out = parse_mixed_dates(s)
        self.assertTrue((out.iloc[:3] == pd.Timestamp("2024-09-15")).all())
        self.assertTrue(out.iloc[3:].isna().all())

    def test_day_first_is_respected(self):
        self.assertEqual(parse_mixed_dates(pd.Series(["03/04/2024"])).iloc[0], pd.Timestamp("2024-04-03"))

    def test_amounts(self):
        s = pd.Series(["\u20a6125,000", "NGN 125,000", "125000.00", "-NGN 125,000", "- 125000", None])
        out = parse_amount(s).tolist()
        self.assertEqual(out[:3], [125000.0] * 3)
        self.assertEqual(out[3:5], [-125000.0] * 2)
        self.assertTrue(pd.isna(out[5]))

    def test_labels(self):
        for raw, want in [("jss2", "JSS 2"), ("J.S.S 2", "JSS 2"), ("P3", "Primary 3"),
                          ("PRIMARY 6", "Primary 6"), ("SSS 1", "SS 1"), ("ss3 ", "SS 3")]:
            self.assertEqual(norm_level(raw), want)
        self.assertEqual(norm_session("2023/2024"), "2023/24")
        self.assertEqual(norm_session("2023-24"), "2023/24")
        self.assertEqual(norm_term("second term"), 2)
        self.assertEqual(norm_term("Term 3"), 3)
        self.assertEqual(norm_method("TRANSFER "), "Bank Transfer")
        self.assertEqual(norm_method(np.nan), "Unknown")


class TestCleanData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = pd.read_csv(DATA_CLEAN / "clean_invoices.csv")
        cls.pay = pd.read_csv(DATA_CLEAN / "clean_payments.csv")
        cls.stu = pd.read_csv(DATA_CLEAN / "clean_students.csv")

    def test_unique_keys(self):
        self.assertTrue(self.inv.invoice_id.is_unique)
        self.assertTrue(self.pay.payment_id.is_unique)
        self.assertTrue(self.stu.student_id.is_unique)
        self.assertFalse(self.inv.duplicated(["student_id", "term_index"]).any())

    def test_value_ranges(self):
        self.assertTrue((self.inv.amount_due > 0).all())
        self.assertTrue((pd.to_datetime(self.inv.issue_date) < pd.to_datetime(self.inv.due_date)).all())
        self.assertTrue(self.inv.class_level.isin(LEVELS).all())

    def test_referential_integrity(self):
        self.assertTrue(self.pay.invoice_id.isin(self.inv.invoice_id).all())
        self.assertTrue(self.inv.student_id.isin(self.stu.student_id).all())

    def test_no_future_payment_dates(self):
        d = pd.to_datetime(self.pay.payment_date.dropna())
        self.assertTrue((d <= pd.Timestamp(EXTRACT_DATE)).all())

    def test_every_injected_defect_was_found(self):
        """The generator logged how many defects it injected; cleaning must find them all."""
        gen = json.loads((ROOT / "data" / "ground_truth" / "generation_log.json").read_text())
        rep = pd.read_csv(ROOT / "reports" / "data_quality_report.csv").set_index("check").rows_affected
        self.assertEqual(rep["duplicate invoice rows"], gen["invoice_duplicate_rows"])
        self.assertEqual(rep["duplicate payment rows"], gen["payment_duplicate_rows"])
        self.assertEqual(rep["orphan payments (invoice_id not in invoices)"], gen["payment_orphans"])
        self.assertEqual(rep["missing amount_due"], gen["invoice_missing_amount"])
        self.assertEqual(rep["negative amount_due"], gen["invoice_negative_amount"])
        self.assertEqual(rep["due_date earlier than issue_date"], gen["invoice_due_before_issue"])

    def test_derived_label_matches_ground_truth(self):
        """Our label, rebuilt from messy payments, should match the simulation's truth."""
        truth = pd.read_csv(ROOT / "data" / "ground_truth" / "invoice_truth.csv")
        m = self.inv[self.inv.label_reliable == 1].merge(truth, on="invoice_id")
        agreement = (m.paid_late == m.late_true.astype(int)).mean()
        self.assertGreater(agreement, 0.995, f"label agreement only {agreement:.4f}")


class TestFeaturesAndLeakage(unittest.TestCase):
    def test_sql_and_pandas_features_agree(self):
        con = sqlite3.connect(DB_PATH)
        sql = pd.read_sql_query("SELECT * FROM v_invoice_features", con)
        con.close()
        py = pd.read_csv(DATA_CLEAN / "clean_invoices.csv")
        from features import history_features
        py = history_features(py)[["invoice_id", "prior_invoices_count", "prior_late_count",
                                   "prior_instalment_count", "last_invoice_late", "fee_change_pct"]]
        m = sql.merge(py, on="invoice_id", suffixes=("_sql", "_py"))
        self.assertEqual(len(m), len(sql))
        for c in ("prior_invoices_count", "prior_late_count", "prior_instalment_count"):
            self.assertTrue((m[f"{c}_sql"] == m[f"{c}_py"]).all(), c)
        self.assertTrue(np.allclose(m.last_invoice_late_sql.fillna(-1), m.last_invoice_late_py.fillna(-1)))
        self.assertTrue(np.allclose(m.fee_change_pct_sql.fillna(0), m.fee_change_pct_py.fillna(0)))

    def test_history_features_never_use_current_label(self):
        """A student's first invoice must have zero history regardless of its own outcome."""
        t = build_model_table()
        first = t[t.prior_invoices_count == 0]
        self.assertTrue((first.prior_late_count == 0).all())
        self.assertTrue((first.has_history == 0).all())

    def test_time_split_has_no_overlap(self):
        t = build_model_table()
        for tr, va in walk_forward_folds(t.term_index):
            self.assertLess(t.term_index.iloc[tr].max(), t.term_index.iloc[va].min())
            self.assertEqual(len(set(tr) & set(va)), 0)


class TestOversampling(unittest.TestCase):
    def test_balances_classes(self):
        X = pd.DataFrame({"a": range(100)})
        y = np.array([1] * 10 + [0] * 90)
        Xr, yr = random_oversample(X, y)
        self.assertEqual(yr.sum(), (yr == 0).sum())

    def test_oversampling_happens_only_inside_fit(self):
        """Validation rows must never be duplicated: predict_proba must not resample."""
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3)); y = (rng.random(200) < 0.1).astype(int)
        m = OversampledClassifier(LogisticRegression(), random_state=0).fit(X, y)
        self.assertEqual(m.predict_proba(X[:7]).shape, (7, 2))


if __name__ == "__main__":
    unittest.main()
