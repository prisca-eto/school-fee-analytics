"""Run the whole pipeline end to end:  python run_all.py

Order: generate raw data -> clean + validate -> build SQL database -> run SQL queries
-> EDA figures -> leakage demo -> train/evaluate models -> Excel report -> tests.
Takes roughly one to two minutes on a laptop.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Generate synthetic raw data", ["src/generate_data.py"]),
    ("Clean and validate", ["src/clean_data.py"]),
    ("Build SQL database", ["src/build_database.py"]),
    ("Run SQL analysis queries", ["src/run_queries.py"]),
    ("Exploratory analysis figures", ["src/eda.py"]),
    ("Leakage demonstration", ["src/leakage_demo.py"]),
    ("Train and evaluate models", ["src/train_model.py"]),
    ("Build Excel report", ["src/build_excel_report.py"]),
    ("Run automated tests", ["-m", "unittest", "discover", "-s", "tests"]),
]

for name, args in STEPS:
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    result = subprocess.run([sys.executable, *args], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"Step failed: {name}")
print("\nAll steps completed.")
