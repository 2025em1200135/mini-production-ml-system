"""Scoring logic shared by the REST API and the batch CLI."""
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR, FEATURES

logger = logging.getLogger("fraud-scorer")


class ScoringError(Exception):
    """Raised when both the main model and the fallback model fail."""


class Scorer:
    def __init__(self, artifact_dir=ARTIFACT_DIR):
        self.preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
        self.primary = joblib.load(artifact_dir / "model.joblib")
        self.fallback = joblib.load(artifact_dir / "baseline_model.joblib")
        with open(artifact_dir / "model_meta.json") as f:
            self.meta = json.load(f)
        self.min_values = pd.Series(self.meta["feature_ranges"]["min"])
        self.max_values = pd.Series(self.meta["feature_ranges"]["max"])

    @property
    def model_version(self):
        return self.meta["model_version"]

    def find_invalid_rows(self, df):
        """True for rows with non-numeric, missing, infinite or negative-amount values."""
        values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        bad = ~np.isfinite(values.to_numpy()).all(axis=1)
        bad |= (values["Amount"] < 0).to_numpy()
        return pd.Series(bad, index=df.index)

    def count_out_of_range(self, df):
        """Number of features per row outside the min/max seen in training."""
        values = df[FEATURES]
        outside = (values < self.min_values) | (values > self.max_values)
        return outside.sum(axis=1)

    def score(self, df):
        """Score rows that have already been validated.

        Tries the main model first. If it fails, the logistic regression baseline
        is used. If that also fails, ScoringError is raised.
        """
        X = self.preprocessor.transform(df[FEATURES])

        try:
            proba = self.primary.predict_proba(X)[:, 1]
            threshold, used, fallback_used = self.meta["threshold"], "lightgbm", False
        except Exception as error:
            logger.warning("Main model failed (%s). Using fallback model.", error)
            try:
                proba = self.fallback.predict_proba(X)[:, 1]
                threshold = self.meta["baseline_threshold"]
                used, fallback_used = "logistic_regression_fallback", True
            except Exception as fallback_error:
                raise ScoringError("Both models failed: " + str(fallback_error)) from fallback_error

        return pd.DataFrame({
            "fraud_probability": proba,
            "is_fraud": proba >= threshold,
            "threshold": threshold,
            "model_used": used,
            "fallback_used": fallback_used,
        }, index=df.index)
