"""Download the Credit Card Fraud dataset (ULB / Kaggle) to data/creditcard.csv.

Run from the repo root:  python scripts/fetch_data.py
"""
import os
import shutil
import sys

import kagglehub

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_PATH  # noqa: E402

path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
DATA_PATH.parent.mkdir(exist_ok=True)
shutil.copy(os.path.join(path, "creditcard.csv"), DATA_PATH)
print("Saved to", DATA_PATH)
