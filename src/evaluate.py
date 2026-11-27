"""Metric calculation and plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold(y_true, proba):
    """Threshold with the highest F1 (use on the validation set only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[np.argmax(f1)])


def recall_at_precision(y_true, proba, min_precision=0.90):
    """Best recall that still keeps precision at or above min_precision."""
    precision, recall, _ = precision_recall_curve(y_true, proba)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def compute_metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "recall_at_precision_90": recall_at_precision(y_true, proba, 0.90),
        "accuracy": float(accuracy_score(y_true, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_pr_curves(y_true, scores, path):
    """scores: dict of {model name: predicted probabilities}."""
    plt.figure(figsize=(6, 4.5))
    for name, proba in scores.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        plt.plot(recall, precision, label=name + " (PR-AUC = " + format(ap, ".3f") + ")")
    plt.axhline(np.mean(y_true), color="grey", linestyle="--", label="No-skill (fraud rate)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (test set)")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(metrics, path, title):
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    plt.figure(figsize=(4, 3.5))
    plt.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(matrix[i, j], ","), ha="center", va="center",
                     color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    plt.xticks([0, 1], ["Legit", "Fraud"])
    plt.yticks([0, 1], ["Legit", "Fraud"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    # Re-evaluate the saved model on the saved test split
    import json

    import joblib
    import pandas as pd

    from src.config import ARTIFACT_DIR, FEATURES, PROCESSED_DIR, TARGET

    test = pd.read_csv(PROCESSED_DIR / "test.csv", index_col="transaction_id")
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACT_DIR / "model.joblib")
    meta = json.load(open(ARTIFACT_DIR / "model_meta.json"))

    proba = model.predict_proba(pre.transform(test[FEATURES]))[:, 1]
    print(json.dumps(compute_metrics(test[TARGET], proba, meta["threshold"]), indent=2))
