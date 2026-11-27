"""Send edge-case and malformed inputs to the API and the batch scorer.

Run from the repo root:  python -m serving.robustness_check
"""
import json
import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app
from src.config import FEATURES, PROCESSED_DIR, REPORT_DIR


class BrokenModel:
    def predict_proba(self, X):
        raise RuntimeError("simulated failure")


def main():
    test = pd.read_csv(PROCESSED_DIR / "test.csv", index_col="transaction_id")
    row = test.iloc[0]
    good = {name: float(row[name]) for name in FEATURES}

    cases = []   # (name, payload or raw body, expected behaviour)

    def with_change(**changes):
        payload = dict(good)
        payload.update(changes)
        return payload

    missing = dict(good)
    del missing["V5"]

    cases.append(("Valid transaction", good, "200 scored"))
    cases.append(("Missing feature (V5)", missing, "422 rejected"))
    cases.append(("Null value", with_change(V3=None), "422 rejected"))
    cases.append(("String instead of number", with_change(V3="abc"), "422 rejected"))
    cases.append(("Negative amount", with_change(Amount=-5.0), "422 rejected"))
    cases.append(("Unknown extra field", with_change(foo=1), "422 rejected"))
    cases.append(("NaN value", '{"V1": NaN}', "422 rejected"))
    cases.append(("Extreme outlier (V1 = 1,000)", with_change(V1=1000.0), "200 scored + warning"))
    cases.append(("Extreme amount (1e9)", with_change(Amount=1e9), "200 scored + warning"))
    cases.append(("Amount = 0", with_change(Amount=0.0), "200 scored"))
    cases.append(("Empty JSON object", {}, "422 rejected"))
    cases.append(("Invalid JSON body", "not json", "422 rejected"))

    results = []
    with TestClient(app) as client:
        for name, body, expected in cases:
            if isinstance(body, str):
                response = client.post("/predict", content=body,
                                       headers={"Content-Type": "application/json"})
            else:
                response = client.post("/predict", json=body)
            data = response.json()
            detail = data.get("warnings") if response.status_code == 200 else "validation error"
            results.append({"case": name, "expected": expected, "status": response.status_code,
                            "detail": detail})

        # Fallback: break the main model and check the baseline takes over
        scorer = client.app.state.scorer
        original = scorer.primary
        scorer.primary = BrokenModel()
        response = client.post("/predict", json=good)
        data = response.json()
        results.append({"case": "Main model fails", "expected": "200 via fallback model",
                        "status": response.status_code, "detail": data.get("model_used")})

        # Both models fail: clear 503 error, no crash
        original_fallback = scorer.fallback
        scorer.fallback = BrokenModel()
        response = client.post("/predict", json=good)
        results.append({"case": "Both models fail", "expected": "503 clear error",
                        "status": response.status_code, "detail": response.json().get("detail")})
        scorer.primary, scorer.fallback = original, original_fallback

        results.append({"case": "GET /health", "expected": "200",
                        "status": client.get("/health").status_code,
                        "detail": client.get("/health").json()["status"]})

    # Batch scorer with bad rows: should score the good rows and flag the bad ones
    from serving.inference import Scorer
    scorer = Scorer()
    batch = test.head(6).copy()
    batch.loc[batch.index[1], "V2"] = float("nan")
    batch.loc[batch.index[2], "Amount"] = -1
    batch.loc[batch.index[3], "V4"] = float("inf")
    invalid = scorer.find_invalid_rows(batch)
    results.append({"case": "Batch: 6 rows, 3 bad (NaN, negative, inf)",
                    "expected": "3 flagged, 3 scored", "status": "n/a",
                    "detail": str(int(invalid.sum())) + " flagged, " + str(int((~invalid).sum())) + " scored"})

    REPORT_DIR.mkdir(exist_ok=True)
    with open(REPORT_DIR / "robustness_results.json", "w") as f:
        json.dump(results, f, indent=2)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
