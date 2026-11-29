-- Relational schema (SQLite dialect). Dates are stored as ISO-8601 text (YYYY-MM-DD).
-- A PostgreSQL version with real DATE / NUMERIC / BOOLEAN types is in sql/postgres/.
PRAGMA foreign_keys = ON;

DROP VIEW  IF EXISTS v_invoice_features;
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS invoices;
DROP TABLE IF EXISTS students;
DROP TABLE IF EXISTS schools;

CREATE TABLE schools (
    school_id    TEXT PRIMARY KEY,
    school_name  TEXT NOT NULL,
    tier         TEXT NOT NULL CHECK (tier IN ('Premium', 'Standard')),
    state        TEXT NOT NULL
);

CREATE TABLE students (
    student_id        TEXT PRIMARY KEY,
    school_id         TEXT NOT NULL REFERENCES schools (school_id),
    has_sibling       TEXT NOT NULL CHECK (has_sibling IN ('Yes', 'No', 'Unknown')),
    preferred_method  TEXT NOT NULL
);

CREATE TABLE invoices (
    invoice_id           TEXT PRIMARY KEY,
    student_id           TEXT    NOT NULL REFERENCES students (student_id),
    school_id            TEXT    NOT NULL REFERENCES schools (school_id),
    session              TEXT    NOT NULL,
    term                 INTEGER NOT NULL CHECK (term BETWEEN 1 AND 3),
    term_index           INTEGER NOT NULL CHECK (term_index BETWEEN 1 AND 6),
    class_level          TEXT    NOT NULL,
    level_group          TEXT    NOT NULL,
    issue_date           TEXT    NOT NULL,
    due_date             TEXT    NOT NULL,
    amount_due           REAL    NOT NULL CHECK (amount_due > 0),
    amount_imputed       TEXT    NOT NULL,
    amount_paid_total    REAL    NOT NULL,
    balance_outstanding  REAL    NOT NULL,
    n_payments           INTEGER NOT NULL,
    paid_in_instalments  INTEGER NOT NULL,
    final_payment_date   TEXT,
    is_fully_paid        INTEGER NOT NULL,
    days_past_due        INTEGER,
    paid_late            INTEGER NOT NULL CHECK (paid_late IN (0, 1)),
    label_reliable       INTEGER NOT NULL CHECK (label_reliable IN (0, 1)),
    UNIQUE (student_id, term_index)
);

CREATE TABLE payments (
    payment_id      TEXT PRIMARY KEY,
    invoice_id      TEXT NOT NULL REFERENCES invoices (invoice_id),
    student_id      TEXT NOT NULL REFERENCES students (student_id),
    payment_date    TEXT,
    amount_paid     REAL NOT NULL CHECK (amount_paid > 0),
    payment_method  TEXT NOT NULL,
    date_valid      INTEGER NOT NULL
);

CREATE INDEX idx_invoices_student ON invoices (student_id, term_index);
CREATE INDEX idx_invoices_school  ON invoices (school_id);
CREATE INDEX idx_payments_invoice ON payments (invoice_id);
