-- PostgreSQL version of the schema (real DATE / NUMERIC types; flags as SMALLINT so
-- the same analytical queries in sql/queries/ run unchanged).
-- NOTE: written to match the SQLite version but NOT executed on a PostgreSQL
-- server in the environment where this project was built. Test it locally.
DROP VIEW  IF EXISTS v_invoice_features;
DROP TABLE IF EXISTS payments, invoices, students, schools CASCADE;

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
    student_id           TEXT NOT NULL REFERENCES students (student_id),
    school_id            TEXT NOT NULL REFERENCES schools (school_id),
    session              TEXT NOT NULL,
    term                 SMALLINT NOT NULL CHECK (term BETWEEN 1 AND 3),
    term_index           SMALLINT NOT NULL CHECK (term_index BETWEEN 1 AND 6),
    class_level          TEXT NOT NULL,
    level_group          TEXT NOT NULL,
    issue_date           DATE NOT NULL,
    due_date             DATE NOT NULL,
    amount_due           NUMERIC(14,2) NOT NULL CHECK (amount_due > 0),
    amount_imputed       TEXT NOT NULL,
    amount_paid_total    NUMERIC(14,2) NOT NULL,
    balance_outstanding  NUMERIC(14,2) NOT NULL,
    n_payments           SMALLINT NOT NULL,
    paid_in_instalments  SMALLINT NOT NULL,
    final_payment_date   DATE,
    is_fully_paid        SMALLINT NOT NULL,
    days_past_due        INTEGER,
    paid_late            SMALLINT NOT NULL CHECK (paid_late IN (0, 1)),
    label_reliable       SMALLINT NOT NULL CHECK (label_reliable IN (0, 1)),
    UNIQUE (student_id, term_index)
);
CREATE TABLE payments (
    payment_id      TEXT PRIMARY KEY,
    invoice_id      TEXT NOT NULL REFERENCES invoices (invoice_id),
    student_id      TEXT NOT NULL REFERENCES students (student_id),
    payment_date    DATE,
    amount_paid     NUMERIC(14,2) NOT NULL CHECK (amount_paid > 0),
    payment_method  TEXT NOT NULL,
    date_valid      SMALLINT NOT NULL
);
CREATE INDEX idx_invoices_student ON invoices (student_id, term_index);
CREATE INDEX idx_invoices_school  ON invoices (school_id);
CREATE INDEX idx_payments_invoice ON payments (invoice_id);

-- Load (run from the project root inside psql):
--   \copy schools  FROM 'data/clean/clean_schools.csv'  CSV HEADER
--   \copy students FROM 'data/clean/clean_students.csv' CSV HEADER
--   \copy invoices FROM 'data/clean/clean_invoices.csv' CSV HEADER
--   \copy payments FROM 'data/clean/clean_payments.csv' CSV HEADER
-- Then create the view by running sql/views/v_invoice_features.sql.
-- (invoices CSV column order matches the table definition above.)
