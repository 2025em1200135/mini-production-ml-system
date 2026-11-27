"""Sanity check: how does the model perform on a time-ordered split?

Train on the first 70% of transactions (by Time), validate on the next 15% and test on the
last 15%. Uses the same preprocessing and the best LightGBM settings found by src.train.
Run from the repo root:  python -m src.temporal_check
"""
import json

import lightgbm as lgb

from src.config import ARTIFACT_DIR, FEATURES, REPORT_DIR, SEED, TARGET
from src.data_pipeline import build_preprocessor, clean_data, load_data
from src.evaluate import compute_metrics, find_best_threshold

df = clean_data(load_data()).sort_values("Time")
n = len(df)
train, val, test = df.iloc[: int(n * 0.70)], df.iloc[int(n * 0.70): int(n * 0.85)], df.iloc[int(n * 0.85):]
print("fraud rows  train/val/test:", int(train[TARGET].sum()), int(val[TARGET].sum()), int(test[TARGET].sum()))

pre = build_preprocessor().fit(train[FEATURES])
params = json.load(open(ARTIFACT_DIR / "model_meta.json"))["best_params"]
model = lgb.LGBMClassifier(
    n_estimators=1000, learning_rate=0.05, num_leaves=params["num_leaves"],
    min_child_samples=params["min_child_samples"], reg_lambda=5, colsample_bytree=0.5,
    subsample=0.8, subsample_freq=1, scale_pos_weight=params["scale_pos_weight"],
    metric="average_precision", random_state=SEED, n_jobs=2, verbose=-1,
)
model.fit(pre.transform(train[FEATURES]), train[TARGET],
          eval_set=[(pre.transform(val[FEATURES]), val[TARGET])],
          callbacks=[lgb.early_stopping(100, verbose=False)])

threshold = find_best_threshold(val[TARGET], model.predict_proba(pre.transform(val[FEATURES]))[:, 1])
metrics = compute_metrics(test[TARGET], model.predict_proba(pre.transform(test[FEATURES]))[:, 1], threshold)
print({k: round(v, 4) for k, v in metrics.items()})

REPORT_DIR.mkdir(exist_ok=True)
json.dump(metrics, open(REPORT_DIR / "temporal_check.json", "w"), indent=2)
