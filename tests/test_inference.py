"""Inference integrity tests. They need the trained artifacts and the saved test split
(run `python -m src.train` first)."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import app
from serving.inference import Scorer, ScoringError
from src.config import ARTIFACT_DIR, FEATURES, PROCESSED_DIR

pytestmark = pytest.mark.skipif(
    not (ARTIFACT_DIR / "model.joblib").exists() or not (PROCESSED_DIR / "test.csv").exists(),
    reason="run `python -m src.train` first",
)


class BrokenModel:
    def predict_proba(self, X):
        raise RuntimeError("boom")


@pytest.fixture(scope="module")
def test_data():
    return pd.read_csv(PROCESSED_DIR / "test.csv", index_col="transaction_id").head(200)


@pytest.fixture()
def scorer():
    return Scorer()


def test_probabilities_are_between_0_and_1(scorer, test_data):
    result = scorer.score(test_data)
    assert result["fraud_probability"].between(0, 1).all()
    assert len(result) == len(test_data)


def test_scorer_matches_direct_model_call(scorer, test_data):
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACT_DIR / "model.joblib")
    expected = model.predict_proba(pre.transform(test_data[FEATURES]))[:, 1]
    assert np.allclose(scorer.score(test_data)["fraud_probability"], expected)


def test_preprocessor_was_fitted_on_training_data_only(test_data):
    """The Amount scaler mean must match the training set, not the test set."""
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    train = pd.read_csv(PROCESSED_DIR / "train.csv", index_col="transaction_id")
    scaler = pre.named_transformers_["amount"].named_steps["scale"]
    assert np.isclose(scaler.mean_[0], np.log1p(train["Amount"]).mean())


def test_invalid_rows_are_detected(scorer, test_data):
    bad = test_data.head(4).copy()
    bad.iloc[0, bad.columns.get_loc("V1")] = np.nan
    bad.iloc[1, bad.columns.get_loc("Amount")] = -1
    bad.iloc[2, bad.columns.get_loc("V2")] = np.inf
    assert scorer.find_invalid_rows(bad).tolist() == [True, True, True, False]


def test_fallback_model_is_used_when_main_model_fails(scorer, test_data):
    scorer.primary = BrokenModel()
    result = scorer.score(test_data.head(5))
    assert result["fallback_used"].all()
    assert (result["model_used"] == "logistic_regression_fallback").all()


def test_error_raised_when_both_models_fail(scorer, test_data):
    scorer.primary = BrokenModel()
    scorer.fallback = BrokenModel()
    with pytest.raises(ScoringError):
        scorer.score(test_data.head(5))


def test_api_predict_and_health(test_data):
    row = test_data.iloc[0]
    payload = {name: float(row[name]) for name in FEATURES}
    payload["transaction_id"] = "abc-1"
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["transaction_id"] == "abc-1"
        assert 0 <= body["fraud_probability"] <= 1
        assert body["fallback_used"] is False


def test_api_rejects_malformed_payload():
    with TestClient(app) as client:
        assert client.post("/predict", json={"V1": 1.0}).status_code == 422
        assert client.post("/predict", content='{"V1": NaN}',
                           headers={"Content-Type": "application/json"}).status_code == 422


def test_api_and_batch_scores_agree(scorer, test_data):
    row = test_data.iloc[[3]]
    payload = {name: float(row.iloc[0][name]) for name in FEATURES}
    batch_score = scorer.score(row)["fraud_probability"].iloc[0]
    with TestClient(app) as client:
        api_score = client.post("/predict", json=payload).json()["fraud_probability"]
    assert np.isclose(api_score, batch_score)
