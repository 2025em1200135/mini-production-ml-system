"""Batch scoring CLI.

Example:
    python -m serving.predict_batch --input data/sample_batch.csv --output predictions.csv
"""
import argparse
import logging
import sys
import time

import numpy as np
import pandas as pd

from serving.inference import Scorer, ScoringError
from src.config import FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("predict_batch")


def parse_args():
    parser = argparse.ArgumentParser(description="Score a CSV file of transactions.")
    parser.add_argument("--input", required=True, help="CSV with V1-V28 and Amount")
    parser.add_argument("--output", required=True, help="where to write the predictions CSV")
    parser.add_argument("--id-col", default="transaction_id",
                        help="column with record IDs (row number is used if missing)")
    return parser.parse_args()


def main():
    args = parse_args()
    start = time.perf_counter()

    df = pd.read_csv(args.input)
    logger.info("Read %d rows from %s", len(df), args.input)

    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        logger.error("Missing required columns: %s", missing_cols)
        sys.exit(2)

    if args.id_col in df.columns:
        record_ids = df[args.id_col]
    else:
        logger.warning("ID column '%s' not found. Using row numbers.", args.id_col)
        record_ids = pd.Series(np.arange(len(df)), index=df.index)

    scorer = Scorer()

    # Rows with bad values are not scored but still appear in the output
    invalid = scorer.find_invalid_rows(df)
    valid_df = df[~invalid].copy()
    valid_df[FEATURES] = valid_df[FEATURES].apply(pd.to_numeric)
    logger.info("%d valid rows, %d invalid rows", len(valid_df), int(invalid.sum()))

    output = pd.DataFrame({"record_id": record_ids, "fraud_probability": np.nan,
                           "is_fraud": pd.NA, "status": "invalid_input", "model_used": ""})

    if len(valid_df) > 0:
        try:
            scores = scorer.score(valid_df)   # one vectorised call for all valid rows
        except ScoringError as error:
            logger.error("Scoring failed: %s", error)
            sys.exit(1)
        output.loc[scores.index, "fraud_probability"] = scores["fraud_probability"]
        output.loc[scores.index, "is_fraud"] = scores["is_fraud"].astype(int)
        output.loc[scores.index, "status"] = "scored"
        output.loc[scores.index, "model_used"] = scores["model_used"]

    output.to_csv(args.output, index=False)

    elapsed = time.perf_counter() - start
    flagged = int((output["is_fraud"] == 1).sum())
    logger.info("Wrote %s | scored %d | flagged as fraud %d | %.2fs | %.0f records/sec",
                args.output, len(valid_df), flagged, elapsed, len(df) / max(elapsed, 1e-9))


if __name__ == "__main__":
    main()
