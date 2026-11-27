"""Train the baseline and the main model, tune the threshold and save artifacts.

Run from the repo root:  python -m src.train
"""
import json
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.config import ARTIFACT_DIR, FEATURES, FIGURE_DIR, REPORT_DIR, SEED
from src.data_pipeline import build_preprocessor, clean_data, load_data, save_splits, split_data
from src.evaluate import compute_metrics, find_best_threshold, plot_confusion, plot_pr_curves

MODEL_VERSION = "1.0.0"


def main():
    start = time.time()
    ARTIFACT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load, clean and split (stratified)
    raw = load_data()
    df = clean_data(raw)
    splits = split_data(df)
    save_splits(splits)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    print("Rows: raw", len(raw), "| clean", len(df), "| train", len(X_train),
          "| val", len(X_val), "| test", len(X_test))

    # 2. Fit the preprocessor on the TRAINING set only, then apply it to the others
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    Xtr = preprocessor.transform(X_train)
    Xva = preprocessor.transform(X_val)
    Xte = preprocessor.transform(X_test)

    # 3. Baselines
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, y_train)
    baseline = LogisticRegression(class_weight="balanced", max_iter=2000)
    baseline.fit(Xtr, y_train)

    # 4. Main model: LightGBM. Strong regularisation is needed because there are
    #    only ~330 fraud rows in the training set (default settings memorise them).
    #    Small search over tree size, leaf size and class weight (scale_pos_weight).
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    weight_options = {"none": 1.0, "mild": 5.0, "sqrt": float(np.sqrt(neg / pos)),
                      "full": neg / pos}

    tuning = []
    best_model, best_ap = None, -1
    for num_leaves in [7, 15]:
        for min_child in [50, 100]:
            for weight_name, weight in weight_options.items():
                model = lgb.LGBMClassifier(
                    n_estimators=1000, learning_rate=0.05, num_leaves=num_leaves,
                    min_child_samples=min_child, reg_lambda=5, colsample_bytree=0.5,
                    subsample=0.8, subsample_freq=1, scale_pos_weight=weight,
                    metric="average_precision", random_state=SEED, n_jobs=2, verbose=-1,
                )
                model.fit(Xtr, y_train, eval_set=[(Xva, y_val)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
                val_ap = average_precision_score(y_val, model.predict_proba(Xva)[:, 1])
                tuning.append({"num_leaves": num_leaves, "min_child_samples": min_child,
                               "class_weight": weight_name,
                               "scale_pos_weight": round(weight, 1),
                               "trees_used": int(model.best_iteration_),
                               "val_pr_auc": round(float(val_ap), 4)})
                print("  leaves", num_leaves, "| min_child", min_child, "| weight",
                      weight_name, "| val PR-AUC", round(val_ap, 4))
                if val_ap > best_ap:
                    best_model, best_ap = model, val_ap

    # 5. Tune the decision threshold on the VALIDATION set
    val_scores = {"logreg": baseline.predict_proba(Xva)[:, 1],
                  "lightgbm": best_model.predict_proba(Xva)[:, 1]}
    thresholds = {name: find_best_threshold(y_val, s) for name, s in val_scores.items()}

    # 6. Evaluate once on the untouched TEST set
    test_scores = {"logreg": baseline.predict_proba(Xte)[:, 1],
                   "lightgbm": best_model.predict_proba(Xte)[:, 1]}
    metrics = {
        "dummy_all_legit": compute_metrics(y_test, dummy.predict_proba(Xte)[:, 1], 0.5),
        "logreg_default_threshold": compute_metrics(y_test, test_scores["logreg"], 0.5),
        "logreg_tuned_threshold": compute_metrics(y_test, test_scores["logreg"], thresholds["logreg"]),
        "lightgbm_default_threshold": compute_metrics(y_test, test_scores["lightgbm"], 0.5),
        "lightgbm_tuned_threshold": compute_metrics(y_test, test_scores["lightgbm"], thresholds["lightgbm"]),
    }
    for name, m in metrics.items():
        print(name, {k: round(v, 4) for k, v in m.items() if k in ("pr_auc", "precision", "recall", "f1")})

    plot_pr_curves(y_test, {"Logistic Regression": test_scores["logreg"],
                            "LightGBM": test_scores["lightgbm"]}, FIGURE_DIR / "pr_curve.png")
    plot_confusion(metrics["lightgbm_tuned_threshold"], FIGURE_DIR / "confusion_lightgbm.png",
                   "LightGBM (tuned threshold)")

    # 7. Save artifacts
    train_raw = X_train[FEATURES]
    meta = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "threshold": thresholds["lightgbm"],
        "baseline_threshold": thresholds["logreg"],
        "train_fraud_rate": float(y_train.mean()),
        "best_params": tuning[int(np.argmax([t["val_pr_auc"] for t in tuning]))],
        "feature_ranges": {"min": train_raw.min().to_dict(), "max": train_raw.max().to_dict()},
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "library_versions": {"scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__},
    }
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(best_model, ARTIFACT_DIR / "model.joblib")
    joblib.dump(baseline, ARTIFACT_DIR / "baseline_model.joblib")
    joblib.dump(train_raw.sample(10000, random_state=SEED), ARTIFACT_DIR / "drift_reference.joblib",
                compress=3)
    json.dump(meta, open(ARTIFACT_DIR / "model_meta.json", "w"), indent=2)

    REPORT_DIR.mkdir(exist_ok=True)
    json.dump(metrics, open(REPORT_DIR / "metrics.json", "w"), indent=2)
    json.dump(tuning, open(REPORT_DIR / "tuning_results.json", "w"), indent=2)
    print("Done in", round(time.time() - start, 1), "seconds")


if __name__ == "__main__":
    main()
