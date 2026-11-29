"""
Generate a SYNTHETIC, deliberately messy school-fee dataset.

Why synthetic?  Real school and payment records are confidential, so this
project never uses them.  Instead we simulate four tables (schools, students,
invoices, payments) from a documented set of assumptions, then inject the kind
of problems real exports contain (mixed date formats, currency symbols in
numbers, inconsistent labels, duplicates, orphan rows, impossible dates...).

Because WE wrote the data-generating process, we can later check that the
cleaning code and the model recover what we planted.  Findings on this data
are therefore a test of the PIPELINE, not facts about real schools.

No personal data is created: students are anonymous IDs only.

Run:  python src/generate_data.py
"""
import json

import numpy as np
import pandas as pd

from config import (DATA_RAW, DUE_OFFSET_DAYS, EXTRACT_DATE, ISSUE_OFFSET_DAYS,
                    LATE_GRACE_DAYS, LEVELS, ROOT, SEED, TERM_CALENDAR,
                    ensure_dirs)

TARGET_LATE_RATE = 0.16  # we calibrate the model intercept to hit roughly this

# Fictional school names (any resemblance to real schools is coincidental).
SCHOOL_NAMES = [
    "Greenfield Academy", "Riverside College", "Sunrise Heritage School",
    "Oakwood Model School", "Crestview Schools", "Bluehill Academy",
    "Maple Grove School", "Lakeview College", "Hillcrest Primary & Junior",
    "Starlight Academy", "Summit Royal School", "Harvest Field School",
]
METHODS = ["Bank Transfer", "Card", "USSD", "POS", "Cash Deposit"]
METHOD_P = [0.55, 0.15, 0.12, 0.08, 0.10]
# Effect of a student's usual payment method on the log-odds of paying late.
METHOD_EFFECT = {"Bank Transfer": 0.0, "Card": -0.30, "USSD": 0.10,
                 "POS": 0.05, "Cash Deposit": 0.35}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------------------------------------------- schools
def make_schools(rng):
    tiers = np.array(["Premium"] * 4 + ["Standard"] * 8)
    rng.shuffle(tiers)
    return pd.DataFrame({
        "school_id": [f"SCH{i:02d}" for i in range(1, 13)],
        "school_name": SCHOOL_NAMES,
        "tier": tiers,
        "state": rng.choice(["Lagos", "Ogun", "FCT", "Rivers"], 12,
                            p=[0.45, 0.20, 0.20, 0.15]),
        "fee_scale": rng.lognormal(0.0, 0.15, 12),       # school-specific fee level
        "fee_increase": rng.uniform(0.10, 0.18, 12),     # session 2 fee rise
        "school_effect": rng.normal(0.0, 0.25, 12),      # school-level lateness shift
    })


# ---------------------------------------------------------------- students
def make_students(rng, schools):
    rows = []
    sid = 1
    for _, s in schools.iterrows():
        for _ in range(int(rng.integers(150, 380))):
            is_new = rng.random() < 0.08                 # joins in session 2
            level0 = int(rng.integers(0, len(LEVELS)))
            if is_new:
                start, end, lvl1, lvl2 = 4, 6, None, level0
            else:
                start = 1
                end = 3 if level0 == len(LEVELS) - 1 else 6   # SS3 leavers
                lvl1, lvl2 = level0, min(level0 + 1, len(LEVELS) - 1)
            rows.append({
                "student_id": f"ST{sid:05d}",
                "school_id": s.school_id,
                "has_sibling": rng.random() < 0.30,
                "preferred_method": rng.choice(METHODS, p=METHOD_P),
                "z": rng.normal(),                       # HIDDEN payment propensity
                "start_term": start, "end_term": end,
                "level_s1": lvl1, "level_s2": lvl2,
                "extra_s1": int(rng.choice([0, 0, 0, 15000, 30000, 45000])),
                "extra_s2": int(rng.choice([0, 0, 0, 15000, 30000, 45000])),
            })
            sid += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- invoices
def make_invoices(rng, schools, students):
    cal = pd.DataFrame(TERM_CALENDAR, columns=["term_index", "session", "term", "start"])
    cal["start"] = pd.to_datetime(cal["start"])
    sch = schools.set_index("school_id")
    rows = []
    for st in students.itertuples(index=False):
        for ti in range(st.start_term, st.end_term + 1):
            sess2 = ti >= 4
            lvl = st.level_s2 if sess2 else st.level_s1
            group = 0 if lvl <= 5 else (1 if lvl <= 8 else 2)
            sc = sch.loc[st.school_id]
            base = [180_000, 260_000, 320_000][group]
            base *= 2.2 if sc.tier == "Premium" else 1.0
            base *= sc.fee_scale * ((1 + sc.fee_increase) if sess2 else 1.0)
            base += st.extra_s2 if sess2 else st.extra_s1
            c = cal.loc[cal.term_index == ti].iloc[0]
            issue = c.start + pd.Timedelta(days=ISSUE_OFFSET_DAYS)
            due = c.start + pd.Timedelta(days=DUE_OFFSET_DAYS)
            rows.append({
                "student_id": st.student_id, "school_id": st.school_id,
                "term_index": ti, "session": c.session, "term": int(c.term),
                "level_idx": int(lvl), "level_group": group,
                "issue_date": issue, "due_date": due,
                "amount_due": float(np.round(base / 5000) * 5000),
            })
    inv = pd.DataFrame(rows)
    inv.insert(0, "invoice_id", [f"INV{i:06d}" for i in range(1, len(inv) + 1)])
    return inv


def simulate_lateness(rng, inv, schools, students):
    """Draw 'paid late' for each invoice from a logistic model (the planted truth)."""
    sch = schools.set_index("school_id")
    stu = students.set_index("student_id")
    df = inv.copy()
    df["premium"] = (df.school_id.map(sch.tier) == "Premium").astype(float)
    df["school_eff"] = df.school_id.map(sch.school_effect)
    df["inc"] = df.school_id.map(sch.fee_increase) * (df.term_index >= 4)
    df["z"] = df.student_id.map(stu.z)
    df["sibling"] = df.student_id.map(stu.has_sibling).astype(float)
    df["method_eff"] = df.student_id.map(stu.preferred_method).map(METHOD_EFFECT)
    med = df.groupby(["school_id", "level_group", "session"])["amount_due"].transform("median")
    df["ratio"] = df.amount_due / med
    df["term_eff"] = df.term.map({1: 0.0, 2: 0.30, 3: 0.15})

    base = (0.95 * df.z + df.school_eff - 0.35 * df.premium + 1.5 * (df.ratio - 1)
            + df.term_eff + 2.0 * df.inc + 0.25 * df.sibling + df.method_eff).to_numpy()
    lo, hi = -8.0, 4.0                                   # bisection for the intercept
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(base + mid).mean() > TARGET_LATE_RATE:
            hi = mid
        else:
            lo = mid
    df["p_late"] = sigmoid(base + (lo + hi) / 2)
    df["late_true"] = rng.random(len(df)) < df.p_late
    return df


def simulate_payments(rng, inv, students):
    """Create payment rows consistent with each invoice's lateness."""
    pref = students.set_index("student_id")["preferred_method"]
    extract = pd.Timestamp(EXTRACT_DATE)
    pay_rows = []
    for r in inv.itertuples(index=False):
        amt, due = r.amount_due, r.due_date
        method = lambda: pref[r.student_id] if rng.random() < 0.8 else rng.choice(METHODS)
        if r.late_true:
            if rng.random() < 0.04:                      # never fully paid
                if rng.random() < 0.35:
                    off = int(rng.integers(0, 46))
                    part = np.round(amt * rng.uniform(0.2, 0.6) / 1000) * 1000
                    pay_rows.append((r.invoice_id, due + pd.Timedelta(days=off), part, method()))
                continue
            final_off = min(LATE_GRACE_DAYS + 1 + int(rng.exponential(18)), 120)
        else:
            final_off = int(np.clip(np.round(rng.normal(-2, 9)), -20, LATE_GRACE_DAYS))
        if rng.random() < 0.12 and final_off - 1 >= -20:  # paid in two instalments
            first_off = int(np.clip(final_off - rng.integers(7, 41), -20, final_off - 1))
            first = np.round(amt * rng.uniform(0.3, 0.7) / 1000) * 1000
            pay_rows.append((r.invoice_id, due + pd.Timedelta(days=first_off), first, method()))
            pay_rows.append((r.invoice_id, due + pd.Timedelta(days=final_off), amt - first, method()))
        else:
            pay_rows.append((r.invoice_id, due + pd.Timedelta(days=final_off), amt, method()))
    pay = pd.DataFrame(pay_rows, columns=["invoice_id", "payment_date", "amount_paid", "payment_method"])
    pay = pay[pay.payment_date <= extract].copy()        # we cannot know the future
    pay = pay.sort_values(["payment_date", "invoice_id"]).reset_index(drop=True)
    pay.insert(0, "payment_id", [f"PAY{i:06d}" for i in range(1, len(pay) + 1)])
    return pay


# ------------------------------------------------------- messy-ification
def messy_date(d, rng):
    r = rng.random()
    if r < 0.70:
        return d.strftime("%Y-%m-%d")
    if r < 0.90:
        return d.strftime("%d/%m/%Y")                    # day first (Nigerian convention)
    return d.strftime("%b %d, %Y")


def messy_amount(x, rng):
    r = rng.random()
    if r < 0.25:
        return f"{x:.2f}"
    if r < 0.55:
        return f"{x:,.0f}"
    if r < 0.80:
        return f"\u20a6{x:,.0f}"
    if r < 0.92:
        return f"NGN {x:,.0f}"
    return str(int(x))


def messy_level(idx, rng):
    name = LEVELS[idx]
    kind, num = name.split()
    opts = {
        "Primary": [name, name.upper(), f"Pri {num}", f"P{num}", name.lower()],
        "JSS": [name, f"JSS{num}", f"jss {num}", f"Jss{num} ", f"J.S.S {num}"],
        "SS": [name, f"SS{num}", f"ss {num}", f"SSS {num}", f"SS{num} "],
    }[kind]
    return opts[int(rng.integers(0, len(opts)))]


def messy_method(m, rng):
    opts = {
        "Bank Transfer": ["Bank Transfer", "transfer", "TRANSFER ", "Bank transfer", "Transfer"],
        "Card": ["Card", "card", "CARD", "Debit Card"],
        "USSD": ["USSD", "ussd", "Ussd "],
        "POS": ["POS", "pos", "POS Terminal"],
        "Cash Deposit": ["Cash Deposit", "cash", "Cash", "bank deposit"],
    }[m]
    return opts[int(rng.integers(0, len(opts)))]


def noisy_id(x, rng, p=0.02):
    r = rng.random()
    if r < p / 2:
        return x + " "
    if r < p:
        return x.lower()
    return x


def build_raw_tables(rng, schools, students, inv, pay):
    log = {}

    # ---- schools
    raw_sch = schools[["school_id", "school_name", "tier", "state"]].copy()
    raw_sch["state"] = [
        {"FCT": rng.choice(["FCT", "F.C.T", "Abuja"])}.get(s, s) if rng.random() < 0.6 else s
        for s in raw_sch.state]
    raw_sch.loc[raw_sch.sample(2, random_state=1).index, "tier"] = ["premium ", "STANDARD"]

    # ---- students
    st = students[["student_id", "school_id", "has_sibling", "preferred_method"]].copy()
    sib_map = {True: ["Y", "Yes", "1", "TRUE"], False: ["N", "No", "0", "FALSE"]}
    st["has_sibling"] = [sib_map[v][int(rng.integers(0, 4))] if rng.random() > 0.05 else np.nan
                         for v in st.has_sibling]
    st["preferred_method"] = [messy_method(m, rng) if rng.random() > 0.05 else np.nan
                              for m in st.preferred_method]
    st["student_id"] = [noisy_id(x, rng) for x in st.student_id]
    dups = st.sample(int(0.005 * len(st)), random_state=2)
    st = pd.concat([st, dups], ignore_index=True)
    log["student_duplicate_rows"] = len(dups)

    # ---- invoices
    ri = pd.DataFrame({
        "invoice_id": inv.invoice_id,
        "student_id": [noisy_id(x, rng) for x in inv.student_id],
        "school_id": inv.school_id,
        "session": [rng.choice([s, s.replace("/", "/20"), s.replace("/", "-"), s + " "], p=[.7, .1, .1, .1])
                    for s in inv.session],
        "term": [rng.choice([str(t), f"Term {t}", ["First", "Second", "Third"][t - 1],
                             ["first term", "second term", "third term"][t - 1]],
                            p=[.55, .25, .1, .1]) for t in inv.term],
        "class_level": [messy_level(i, rng) for i in inv.level_idx],
        "issue_date": [messy_date(d, rng) for d in inv.issue_date],
        "due_date": [messy_date(d, rng) for d in inv.due_date],
        "amount_due": [messy_amount(a, rng) for a in inv.amount_due],
    })
    n = len(ri)
    miss = ri.sample(int(0.01 * n), random_state=3).index
    ri.loc[miss, "amount_due"] = np.nan
    log["invoice_missing_amount"] = len(miss)
    neg = ri.drop(miss).sample(int(0.004 * n), random_state=4).index
    ri.loc[neg, "amount_due"] = "-" + ri.loc[neg, "amount_due"].astype(str)
    log["invoice_negative_amount"] = len(neg)
    swap = ri.drop(index=list(miss) + list(neg)).sample(int(0.003 * n), random_state=5).index
    ri.loc[swap, ["issue_date", "due_date"]] = ri.loc[swap, ["due_date", "issue_date"]].to_numpy()
    log["invoice_due_before_issue"] = len(swap)
    inv_dups = ri.sample(int(0.01 * n), random_state=6)
    ri = pd.concat([ri, inv_dups], ignore_index=True)
    log["invoice_duplicate_rows"] = len(inv_dups)

    # ---- payments
    stu_of = inv.set_index("invoice_id")["student_id"]
    rp = pd.DataFrame({
        "payment_id": pay.payment_id,
        "invoice_id": pay.invoice_id,
        "student_id": [noisy_id(stu_of[i], rng) for i in pay.invoice_id],
        "payment_date": [messy_date(d, rng) for d in pay.payment_date],
        "amount_paid": [messy_amount(a, rng) for a in pay.amount_paid],
        "payment_method": [messy_method(m, rng) for m in pay.payment_method],
    })
    m = len(rp)
    fut = rp.sample(int(0.003 * m), random_state=7).index
    rp.loc[fut, "payment_date"] = "2026-03-15"           # impossible: after extract date
    log["payment_future_date"] = len(fut)
    orphans = rp.sample(int(0.004 * m), random_state=8).copy()
    orphans["payment_id"] = [f"PAY9{i:05d}" for i in range(len(orphans))]
    orphans["invoice_id"] = [f"INV9{i:05d}" for i in range(len(orphans))]
    log["payment_orphans"] = len(orphans)
    pay_dups = rp.sample(int(0.01 * m), random_state=9)
    log["payment_duplicate_rows"] = len(pay_dups)
    rp = pd.concat([rp, orphans, pay_dups], ignore_index=True).sample(frac=1, random_state=10)
    return raw_sch, st, ri, rp, log


def main():
    ensure_dirs()
    rng = np.random.default_rng(SEED)
    schools = make_schools(rng)
    students = make_students(rng, schools)
    inv = make_invoices(rng, schools, students)
    inv = simulate_lateness(rng, inv, schools, students)
    pay = simulate_payments(rng, inv, students)

    raw_sch, raw_st, raw_inv, raw_pay, log = build_raw_tables(rng, schools, students, inv, pay)
    raw_sch.to_csv(DATA_RAW / "raw_schools.csv", index=False)
    raw_st.to_csv(DATA_RAW / "raw_students.csv", index=False)
    raw_inv.to_csv(DATA_RAW / "raw_invoices.csv", index=False)
    raw_pay.to_csv(DATA_RAW / "raw_payments.csv", index=False)

    # Ground truth: used ONLY by tests to check the pipeline. Never a model input.
    gt = ROOT / "data" / "ground_truth"
    gt.mkdir(exist_ok=True)
    inv[["invoice_id", "late_true", "p_late"]].to_csv(gt / "invoice_truth.csv", index=False)
    log.update({"n_schools": len(schools), "n_students": len(students),
                "n_invoices": len(inv), "n_payments": len(pay),
                "true_late_rate": round(float(inv.late_true.mean()), 4)})
    (gt / "generation_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
