"""Create the SQLite database from schema.sql and load the cleaned CSV files.

Run:  python src/build_database.py
"""
import sqlite3

import pandas as pd

from config import DATA_CLEAN, DB_PATH, SQL_DIR, ensure_dirs


def build():
    ensure_dirs()
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.executescript((SQL_DIR / "schema.sql").read_text())
    for table in ("schools", "students", "invoices", "payments"):
        df = pd.read_csv(DATA_CLEAN / f"clean_{table}.csv")
        df = df.astype({c: "int64" for c in df.columns
                        if df[c].dtype == bool})          # bool -> 0/1 for SQLite
        df.to_sql(table, con, if_exists="append", index=False)
    con.executescript((SQL_DIR / "views" / "v_invoice_features.sql").read_text())
    con.commit()
    for table in ("schools", "students", "invoices", "payments"):
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table:9s} {n:>7,d} rows")
    fk = con.execute("PRAGMA foreign_key_check").fetchall()
    print("foreign key violations:", len(fk))
    con.close()


if __name__ == "__main__":
    build()
