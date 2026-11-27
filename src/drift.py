"""Drift metrics (PSI and KS test) and a demo comparing three scenarios."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, FEATURES, FIGURE_DIR, PROCESSED_DIR, REPORT_DIR

PSI_WARN = 0.10   # moderate shift
PSI_ALERT = 0.25  # significant shift
KS_ALERT = 0.10   # KS statistic (p-values are always tiny with large samples)


def psi(reference, current, bins=10):
    """Population Stability Index using quantile bins taken from the reference data."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share = np.clip(ref_share, 1e-4, None)
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(reference, current):
    rows = []
    for col in FEATURES:
        ks = ks_2samp(reference[col], current[col])
        rows.append({"feature": col, "psi": psi(reference[col], current[col]),
                     "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue)})
    report = pd.DataFrame(rows).set_index("feature")
    report["status"] = np.where(report["psi"] > PSI_ALERT, "alert",
                                np.where(report["psi"] > PSI_WARN, "warning", "ok"))
    return report


def summarise(report):
    return {
        "features_alert": int((report["status"] == "alert").sum()),
        "features_warning": int((report["status"] == "warning").sum()),
        "max_psi": float(report["psi"].max()),
        "max_ks": float(report["ks_stat"].max()),
        "top_features": report["psi"].sort_values(ascending=False).head(5).round(3).to_dict(),
    }


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data_pipeline import clean_data, load_data

    reference = joblib.load(ARTIFACT_DIR / "drift_reference.joblib")
    test = pd.read_csv(PROCESSED_DIR / "test.csv", index_col="transaction_id")

    # A: held-out test data (same period) - should show no drift
    scenario_a = test[FEATURES]

    # B: simulated drift - larger amounts and a shift in two PCA features
    scenario_b = test[FEATURES].copy()
    scenario_b["Amount"] = scenario_b["Amount"] * 2.5
    scenario_b["V14"] = scenario_b["V14"] - 1.0
    scenario_b["V17"] = scenario_b["V17"] + 1.0

    # C: natural drift - first half of the 2 days vs second half (needs Time)
    full = clean_data(load_data())
    cut = full["Time"].median()
    early, late = full[full["Time"] < cut][FEATURES], full[full["Time"] >= cut][FEATURES]

    results, reports = {}, {}
    reports["A_holdout_test"] = drift_report(reference, scenario_a)
    reports["B_simulated_shift"] = drift_report(reference, scenario_b)
    reports["C_late_vs_early_half"] = drift_report(early, late)

    for name, rep in reports.items():
        results[name] = summarise(rep)
        print(name, json.dumps(results[name]))

    REPORT_DIR.mkdir(exist_ok=True)
    json.dump(results, open(REPORT_DIR / "drift_results.json", "w"), indent=2)

    # Figure: PSI of the 8 most shifted features in scenario B and C
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in zip(axes, ["B_simulated_shift", "C_late_vs_early_half"],
                              ["Simulated shift vs training", "Late half vs early half"]):
        top = reports[key]["psi"].sort_values(ascending=False).head(8)
        top[::-1].plot(kind="barh", ax=ax)
        ax.axvline(PSI_WARN, color="orange", linestyle="--")
        ax.axvline(PSI_ALERT, color="red", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("PSI")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "drift_psi.png", dpi=150)
