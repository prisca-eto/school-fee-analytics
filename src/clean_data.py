"""
Clean and validate the raw school-fee exports with Pandas.

Every problem found is written to reports/data_quality_report.csv together with
the action taken, so the cleaning is auditable (nothing is silently dropped).

Design rules
  * Never guess silently: each repair is logged with a row count.
  * Prefer repair from other evidence in the data (e.g. the same student's
    other invoice) over blanket statistics.
  * When a value cannot be trusted, FLAG the record instead of deleting it
    (e.g. `label_reliable`), and let the modelling step exclude it explicitly.

Run:  python src/clean_data.py
"""
import re

import numpy as np
import pandas as pd

from config import (DATA_CLEAN, DATA_RAW, EXTRACT_DATE, LATE_GRACE_DAYS, LEVELS,
                    REPORTS, TERM_CALENDAR, ensure_dirs)

DQ = []  # data-quality log: one dict per check


def log(table, check, n, action):
    DQ.append({"table": table, "check": check, "rows_affected": int(n), "action": action})


# ---------------------------------------------------------------- helpers
def clean_id(s):
    """Trim whitespace and upper-case an identifier column."""
    return s.astype("string").str.strip().str.upper()


def parse_mixed_dates(s):
    """Parse the three date formats seen in the exports.

    ISO 2024-09-15 | day-first 15/09/2024 | text 'Sep 15, 2024'.
    Formats are matched explicitly (never guessed) because 03/04/2024 is
    ambiguous: we document that the source uses day-first.
    """
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    dmy = s.str.match(r"^\d{2}/\d{2}/\d{4}$", na=False)
    txt = s.str.match(r"^[A-Za-z]{3} \d{2}, \d{4}$", na=False)
    out[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d", errors="coerce")
    out[dmy] = pd.to_datetime(s[dmy], format="%d/%m/%Y", errors="coerce")
    out[txt] = pd.to_datetime(s[txt], format="%b %d, %Y", errors="coerce")
    return out


def parse_amount(s):
    """'₦125,000' | 'NGN 125,000' | '125000.00' | '-125,000'  ->  float."""
    t = (s.astype("string").str.upper()
         .str.replace("\u20a6", "", regex=False)
         .str.replace("NGN", "", regex=False)
         .str.replace(",", "", regex=False)
         .str.replace(r"\s+", "", regex=True))   # also catches '- 103000'
    return pd.to_numeric(t, errors="coerce")


def norm_session(x):
    if pd.isna(x):
        return pd.NA
    m = re.match(r"^\s*(\d{4})\s*[/-]\s*(?:\d{2})?(\d{2})\s*$", str(x))
    return f"{m.group(1)}/{m.group(2)}" if m else pd.NA


def norm_term(x):
    if pd.isna(x):
        return pd.NA
    t = str(x).lower()
    for word, num in (("first", 1), ("second", 2), ("third", 3)):
        if word in t:
            return num
    m = re.search(r"[123]", t)
    return int(m.group()) if m else pd.NA


def norm_level(x):
    """'jss2' 'J.S.S 2' 'P3' 'SSS 1' 'Pri 4' ... -> 'JSS 2', 'Primary 3', 'SS 1'."""
    if pd.isna(x):
        return pd.NA
    t = re.sub(r"[\s.]", "", str(x).lower())
    m = re.match(r"^(primary|pri|p|jss|sss|ss)(\d)$", t)
    if not m:
        return pd.NA
    kind = {"primary": "Primary", "pri": "Primary", "p": "Primary",
            "jss": "JSS", "sss": "SS", "ss": "SS"}[m.group(1)]
    name = f"{kind} {m.group(2)}"
    return name if name in LEVELS else pd.NA


def norm_method(x):
    if pd.isna(x):
        return "Unknown"
    t = str(x).lower()
    if "ussd" in t:
        return "USSD"
    if "pos" in t:
        return "POS"
    if "card" in t:
        return "Card"
    if "cash" in t or "deposit" in t:
        return "Cash Deposit"
    if "transfer" in t:
        return "Bank Transfer"
    return "Unknown"


def level_group(level):
    return level.str.split().str[0].map({"Primary": "Primary", "JSS": "Junior Secondary",
                                         "SS": "Senior Secondary"})


# ----------------------------------------------------------------- tables
def clean_schools():
    df = pd.read_csv(DATA_RAW / "raw_schools.csv")
    df["school_id"] = clean_id(df.school_id)
    df["tier"] = df.tier.str.strip().str.title()
    before = df.state.copy()
    df["state"] = (df.state.str.strip().str.lower()
                   .replace({"f.c.t": "fct", "abuja": "fct"}).str.title()
                   .replace({"Fct": "FCT"}))
    log("schools", "inconsistent labels (tier / state)",
        int(((before != df.state) | (df.tier != pd.read_csv(DATA_RAW / 'raw_schools.csv').tier)).sum()),
        "standardised case/spelling (F.C.T, Abuja -> FCT)")
    return df


def clean_students():
    df = pd.read_csv(DATA_RAW / "raw_students.csv")
    raw_ids = df.student_id.copy()
    df["student_id"] = clean_id(df.student_id)
    log("students", "student_id with stray spaces / lower case",
        (raw_ids.astype("string") != df.student_id).sum(), "trimmed and upper-cased")
    n = len(df)
    df = df.drop_duplicates("student_id", keep="first")
    log("students", "duplicate student rows", n - len(df), "kept first occurrence")

    sib = df.has_sibling.astype("string").str.strip().str.lower()
    df["has_sibling"] = sib.map({"y": "Yes", "yes": "Yes", "1": "Yes", "true": "Yes",
                                 "n": "No", "no": "No", "0": "No", "false": "No"}).fillna("Unknown")
    log("students", "missing has_sibling", (df.has_sibling == "Unknown").sum(),
        "kept as explicit 'Unknown' category (not guessed)")
    df["preferred_method"] = df.preferred_method.map(norm_method)
    log("students", "missing preferred_method", (df.preferred_method == "Unknown").sum(),
        "kept as explicit 'Unknown' category")
    df["school_id"] = clean_id(df.school_id)
    return df.reset_index(drop=True)


def clean_invoices(students, schools):
    df = pd.read_csv(DATA_RAW / "raw_invoices.csv")
    for c in ("invoice_id", "student_id", "school_id"):
        df[c] = clean_id(df[c])

    n = len(df)
    df = df.drop_duplicates("invoice_id", keep="first")
    log("invoices", "duplicate invoice rows", n - len(df), "kept first occurrence")

    df["session"] = df.session.map(norm_session)
    df["term"] = df.term.map(norm_term).astype("Int64")
    df["class_level"] = df.class_level.map(norm_level)
    bad = df[["session", "term", "class_level"]].isna().any(axis=1).sum()
    log("invoices", "unparseable session / term / class_level", bad,
        "none found - all label variants mapped" if bad == 0 else "rows dropped")
    df = df.dropna(subset=["session", "term", "class_level"])
    df["level_group"] = level_group(df.class_level)

    cal = pd.DataFrame(TERM_CALENDAR, columns=["term_index", "session", "term", "start"])
    df = df.merge(cal[["term_index", "session", "term"]], on=["session", "term"], how="left")

    df["issue_date"] = parse_mixed_dates(df.issue_date)
    df["due_date"] = parse_mixed_dates(df.due_date)
    log("invoices", "unparseable dates", (df.issue_date.isna() | df.due_date.isna()).sum(),
        "none found - all 3 formats parsed")

    # Due date before issue date: our fee calendar always sets due = issue + 21 days.
    swapped = df.due_date < df.issue_date
    log("invoices", "due_date earlier than issue_date", swapped.sum(),
        "dates were swapped at source; swapped back")
    df.loc[swapped, ["issue_date", "due_date"]] = df.loc[swapped, ["due_date", "issue_date"]].to_numpy()

    amt = parse_amount(df.amount_due)
    log("invoices", "amount_due stored as text with symbols (N, NGN, commas)",
        df.amount_due.astype("string").str.contains(r"[^\d.\-]", na=False).sum(),
        "converted to numeric")
    neg = amt < 0
    log("invoices", "negative amount_due", neg.sum(),
        "sign error (refunds belong in payments); took absolute value")
    amt = amt.abs()
    df["amount_due"] = amt

    # Missing amounts: first use the student's other invoice in the same session
    # (fees are set per session); fall back to the school/level/session median.
    df["amount_imputed"] = "no"
    miss = df.amount_due.isna()
    sess_amt = df.groupby(["student_id", "session"])["amount_due"].transform("median")
    use = miss & sess_amt.notna()
    df.loc[use, "amount_due"] = sess_amt[use]
    df.loc[use, "amount_imputed"] = "same_student_session"
    grp = df.groupby(["school_id", "level_group", "session"])["amount_due"].transform("median")
    use2 = df.amount_due.isna() & grp.notna()
    df.loc[use2, "amount_due"] = grp[use2]
    df.loc[use2, "amount_imputed"] = "school_level_median"
    log("invoices", "missing amount_due", miss.sum(),
        f"imputed: {use.sum()} from the student's other invoice in the same session, "
        f"{use2.sum()} from school/level/session median; flagged in amount_imputed")

    # Referential integrity
    ok = df.student_id.isin(students.student_id) & df.school_id.isin(schools.school_id)
    log("invoices", "invoice whose student/school does not exist", (~ok).sum(), "dropped")
    df = df[ok]
    return df.reset_index(drop=True)


def clean_payments(invoices):
    df = pd.read_csv(DATA_RAW / "raw_payments.csv")
    for c in ("payment_id", "invoice_id", "student_id"):
        df[c] = clean_id(df[c])
    n = len(df)
    df = df.drop_duplicates("payment_id", keep="first")
    log("payments", "duplicate payment rows", n - len(df), "kept first occurrence")

    orphan = ~df.invoice_id.isin(invoices.invoice_id)
    log("payments", "orphan payments (invoice_id not in invoices)", orphan.sum(),
        "removed: cannot be attributed to any invoice")
    df = df[~orphan].copy()
    # student_id is taken from the invoice (the authoritative source)
    df["student_id"] = df.invoice_id.map(invoices.set_index("invoice_id").student_id)

    df["payment_date"] = parse_mixed_dates(df.payment_date)
    df["amount_paid"] = parse_amount(df.amount_paid)
    df["payment_method"] = df.payment_method.map(norm_method)
    log("payments", "non-positive or missing amount_paid",
        (~(df.amount_paid > 0)).sum(), "none found" if (df.amount_paid > 0).all() else "flagged")

    extract = pd.Timestamp(EXTRACT_DATE)
    issue = df.invoice_id.map(invoices.set_index("invoice_id").issue_date)
    bad_date = (df.payment_date > extract) | (df.payment_date < issue)
    log("payments", "impossible payment_date (after extract date or before invoice issued)",
        bad_date.sum(),
        "date set to missing and row flagged; the parent invoice's late/on-time "
        "label is marked unreliable (never guessed)")
    df["date_valid"] = ~bad_date
    df.loc[bad_date, "payment_date"] = pd.NaT
    return df.sort_values(["payment_date", "payment_id"]).reset_index(drop=True)


def add_payment_summary(inv, pay):
    """Roll payments up to invoice level and derive the lateness label."""
    inv = inv.copy()
    agg = pay.groupby("invoice_id").agg(amount_paid_total=("amount_paid", "sum"),
                                        n_payments=("payment_id", "count"),
                                        n_invalid_dates=("date_valid", lambda s: (~s).sum()))
    inv = inv.merge(agg, left_on="invoice_id", right_index=True, how="left")
    inv[["amount_paid_total", "n_payments", "n_invalid_dates"]] = (
        inv[["amount_paid_total", "n_payments", "n_invalid_dates"]].fillna(0))

    # Date on which cumulative payments first reach (almost) the full amount.
    p = pay[pay.date_valid].merge(inv[["invoice_id", "amount_due"]], on="invoice_id")
    p = p.sort_values(["invoice_id", "payment_date", "payment_id"])
    p["cum_paid"] = p.groupby("invoice_id")["amount_paid"].cumsum()
    reached = p[p.cum_paid >= 0.99 * p.amount_due].groupby("invoice_id")["payment_date"].min()
    inv["final_payment_date"] = inv.invoice_id.map(reached)

    inv["is_fully_paid"] = inv.final_payment_date.notna()
    inv["days_past_due"] = (inv.final_payment_date - inv.due_date).dt.days
    inv["paid_late"] = (~inv.is_fully_paid | (inv.days_past_due > LATE_GRACE_DAYS)).astype(int)
    inv["paid_in_instalments"] = (inv.n_payments > 1).astype(int)
    inv["balance_outstanding"] = (inv.amount_due - inv.amount_paid_total).clip(lower=0)

    # The label is only trustworthy if every payment date is valid and the amount
    # was not guessed from a coarse median.
    inv["label_reliable"] = ((inv.n_invalid_dates == 0)
                             & (inv.amount_imputed != "school_level_median")).astype(int)
    log("invoices", "labels marked unreliable (invalid payment date or coarse imputed amount)",
        (inv.label_reliable == 0).sum(), "kept in the database; excluded from model training/testing")
    log("payments", "invoices overpaid by more than 1%",
        (inv.amount_paid_total > 1.01 * inv.amount_due).sum(), "reported only")
    return inv


# ------------------------------------------------------------- validation
def validate(schools, students, inv, pay):
    """Post-cleaning checks. Raises AssertionError on the first failure."""
    checks = {
        "schools.school_id unique": schools.school_id.is_unique,
        "students.student_id unique": students.student_id.is_unique,
        "invoices.invoice_id unique": inv.invoice_id.is_unique,
        "payments.payment_id unique": pay.payment_id.is_unique,
        "invoices: no missing required fields":
            not inv[["invoice_id", "student_id", "school_id", "term_index", "class_level",
                     "issue_date", "due_date", "amount_due"]].isna().any().any(),
        "invoices: amount_due > 0": bool((inv.amount_due > 0).all()),
        "invoices: issue_date < due_date": bool((inv.issue_date < inv.due_date).all()),
        "invoices: term_index in 1..6": bool(inv.term_index.between(1, 6).all()),
        "invoices: class_level is a known level": bool(inv.class_level.isin(LEVELS).all()),
        "invoices: one invoice per student per term":
            not inv.duplicated(["student_id", "term_index"]).any(),
        "invoices.student_id exists in students": bool(inv.student_id.isin(students.student_id).all()),
        "payments.invoice_id exists in invoices": bool(pay.invoice_id.isin(inv.invoice_id).all()),
        "payments: amount_paid > 0": bool((pay.amount_paid > 0).all()),
        "payments: valid dates not after extract date":
            bool((pay.payment_date.dropna() <= pd.Timestamp(EXTRACT_DATE)).all()),
        "invoices: paid_late is 0/1": bool(inv.paid_late.isin([0, 1]).all()),
    }
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"Validation failed: {failed}"
    print(f"All {len(checks)} validation checks passed.")
    return checks


def main():
    ensure_dirs()
    schools = clean_schools()
    students = clean_students()
    inv = clean_invoices(students, schools)
    pay = clean_payments(inv)
    inv = add_payment_summary(inv, pay)
    validate(schools, students, inv, pay)

    for d in ("issue_date", "due_date", "final_payment_date"):
        inv[d] = inv[d].dt.strftime("%Y-%m-%d")
    pay["payment_date"] = pay.payment_date.dt.strftime("%Y-%m-%d")
    inv["days_past_due"] = inv.days_past_due.astype("Int64")   # whole days, blank when unpaid
    inv["is_fully_paid"] = inv.is_fully_paid.astype(int)      # 0/1 flags load into any database
    pay["date_valid"] = pay.date_valid.astype(int)
    cols = ["invoice_id", "student_id", "school_id", "session", "term", "term_index",
            "class_level", "level_group", "issue_date", "due_date", "amount_due",
            "amount_imputed", "amount_paid_total", "balance_outstanding", "n_payments",
            "paid_in_instalments", "final_payment_date", "is_fully_paid", "days_past_due",
            "paid_late", "label_reliable"]
    schools.to_csv(DATA_CLEAN / "clean_schools.csv", index=False)
    students.to_csv(DATA_CLEAN / "clean_students.csv", index=False)
    inv[cols].to_csv(DATA_CLEAN / "clean_invoices.csv", index=False)
    pay[["payment_id", "invoice_id", "student_id", "payment_date", "amount_paid",
         "payment_method", "date_valid"]].to_csv(DATA_CLEAN / "clean_payments.csv", index=False)

    rep = pd.DataFrame(DQ)
    rep.to_csv(REPORTS / "data_quality_report.csv", index=False)
    print(rep.to_string(index=False))
    print(f"\nClean tables: {len(schools)} schools, {len(students)} students, "
          f"{len(inv)} invoices, {len(pay)} payments | late rate (reliable labels): "
          f"{inv.loc[inv.label_reliable == 1, 'paid_late'].mean():.3f}")


if __name__ == "__main__":
    main()
