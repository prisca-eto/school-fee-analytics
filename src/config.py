"""Central configuration: paths and constants shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_CLEAN = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "fee_analytics.db"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

SEED = 42

# The "data extract" date: payments made after this date are not yet known.
EXTRACT_DATE = "2025-08-01"

# An invoice is "late" if it is fully paid more than this many days after its
# due date, or is still not fully paid at the extract date.
LATE_GRACE_DAYS = 14

# Fee calendar. issue date = term start - 14 days, due date = term start + 7 days.
ISSUE_OFFSET_DAYS = -14
DUE_OFFSET_DAYS = 7
# (term_index, session, term, term_start_date)
TERM_CALENDAR = [
    (1, "2023/24", 1, "2023-09-11"),
    (2, "2023/24", 2, "2024-01-08"),
    (3, "2023/24", 3, "2024-04-22"),
    (4, "2024/25", 1, "2024-09-09"),
    (5, "2024/25", 2, "2025-01-06"),
    (6, "2024/25", 3, "2025-04-21"),
]
LEVELS = (
    [f"Primary {i}" for i in range(1, 7)]
    + [f"JSS {i}" for i in range(1, 4)]
    + [f"SS {i}" for i in range(1, 4)]
)


def ensure_dirs():
    for p in (DATA_RAW, DATA_CLEAN, REPORTS, FIGURES, MODELS, REPORTS / "sql"):
        p.mkdir(parents=True, exist_ok=True)
