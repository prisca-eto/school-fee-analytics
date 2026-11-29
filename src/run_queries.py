"""Run every query in sql/queries/ and save the result tables to reports/sql/.

Run:  python src/run_queries.py
"""
import sqlite3

import pandas as pd

from config import DB_PATH, REPORTS, SQL_DIR

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def main():
    out = REPORTS / "sql"
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    for path in sorted((SQL_DIR / "queries").glob("*.sql")):
        df = pd.read_sql_query(path.read_text(), con)
        df.to_csv(out / f"{path.stem}.csv", index=False)
        print(f"\n=== {path.stem} ===")
        print(df.to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
