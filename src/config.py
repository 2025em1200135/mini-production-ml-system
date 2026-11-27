"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

SEED = 42
TARGET = "Class"

# Time is dropped: it is seconds since the first transaction of the dataset,
# so it would not mean the same thing in production (see EDA notebook).
V_FEATURES = ["V" + str(i) for i in range(1, 29)]
FEATURES = V_FEATURES + ["Amount"]
