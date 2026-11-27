"""Build the PDF report from the result files in reports/.

Run from the repo root:
    python scripts/build_report.py --name "Your Name" --student-id 2023HTxxxxx \
        --repo https://github.com/<user>/mini-production-ml-system
"""
import argparse
import json
import os
import sys

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import ARTIFACT_DIR, FIGURE_DIR, PROCESSED_DIR, REPORT_DIR, ROOT  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="Your Full Name")
parser.add_argument("--student-id", default="YourStudentID")
parser.add_argument("--repo", default="https://github.com/2025em1200135/mini-production-ml-system")
args = parser.parse_args()

# ---------- load results ----------
metrics = json.load(open(REPORT_DIR / "metrics.json"))
tuning = pd.DataFrame(json.load(open(REPORT_DIR / "tuning_results.json")))
bench = json.load(open(REPORT_DIR / "benchmark_results.json"))
robust = json.load(open(REPORT_DIR / "robustness_results.json"))
drift = json.load(open(REPORT_DIR / "drift_results.json"))
temporal = json.load(open(REPORT_DIR / "temporal_check.json"))
meta = json.load(open(ARTIFACT_DIR / "model_meta.json"))
sizes = meta["split_sizes"]

frauds = {
    "train": round(sizes["train"] * meta["train_fraud_rate"]),
    "test": (
        metrics["lightgbm_tuned_threshold"]["tp"]
        + metrics["lightgbm_tuned_threshold"]["fn"]
    )
}

frauds["val"] = 473 - frauds["train"] - frauds["test"]
lgb_m = metrics["lightgbm_tuned_threshold"]
lr_m = metrics["logreg_tuned_threshold"]
seq = bench["api"]["sequential"]
con = bench["api"]["concurrent_8_clients"]
batch = bench["batch_in_memory"]
cli = bench["batch_cli_end_to_end"]

# ---------- styles ----------
base = getSampleStyleSheet()
BLUE = colors.HexColor("#2b6cb0")
body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.4,
                      spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#4a5568"))
cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=9.6, spaceAfter=0)
cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
h1 = ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=16,
                    textColor=BLUE, spaceBefore=8, spaceAfter=4, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                    textColor=colors.HexColor("#2d3748"), spaceBefore=6, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24,
                       textColor=colors.HexColor("#1a365d"), alignment=0, spaceAfter=2)
subtitle = ParagraphStyle("subtitle", parent=body, fontSize=11, leading=14, textColor=colors.HexColor("#4a5568"))
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(text, bullet, bulletText="•") for text in items]


def table(rows, widths, header=True, align_right_from=None, zebra=True):
    data = []
    for i, row in enumerate(rows):
        style = cell_b if (header and i == 0) else cell
        data.append([Paragraph(str(c), style) for c in row])
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    cmds = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        cmds.append(("BACKGROUND", (0, 0), (-1, 0), BLUE))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7fafc")))
    t.setStyle(TableStyle(cmds))
    return KeepTogether([t])


def figure(name, width_cm, caption):
    path = str(FIGURE_DIR / name)
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    img = Image(path, width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, P(caption, small), Spacer(1, 4)])


def f3(x):
    return format(x, ".3f")


story = []

# =============== Title block ===============
story += [
    P("Mini Production ML System", title),
    P("Financial Transaction Fraud Detection: from formulation and preprocessing to serving, "
      "profiling and drift monitoring", subtitle),
    Spacer(1, 6),
    table([["Student", args.name, "Student ID", args.student_id],
      ["Course", "ML Model Engineering", "Use case", "Option B: Transaction Fraud Detection"],
           ["Code repository", '<link href="%s" color="blue">%s</link>' % (args.repo, args.repo), "Dataset",
            "Credit Card Fraud (ULB / Kaggle)"]],
          [2.6, 7.4, 2.4, 5.0], header=False, zebra=False),
    Spacer(1, 8),
    P("Summary", h2),
    P("This report describes a complete, reproducible fraud-detection system. A LightGBM model scores "
      "credit card transactions through a FastAPI service and a batch CLI. On a held-out test set of %s transactions "
      "(%d frauds) it reaches PR-AUC %s and F1 %s, against PR-AUC %s and F1 %s for a logistic regression baseline. "
      "The API answers in %s ms (p50) and %s ms (p99) on a 2-vCPU machine, rejects malformed input with HTTP 422, and "
      "falls back to the baseline model if the main model fails. A PSI/KS drift module detects "
      "injected shifts and is the basis of the monitoring plan in Section 5."
      % (format(sizes["test"], ","), frauds["test"], f3(lgb_m["pr_auc"]), f3(lgb_m["f1"]), f3(lr_m["pr_auc"]),
         f3(lr_m["f1"]), seq["p50_ms"], seq["p99_ms"])),
    table([["Model (test set)", "PR-AUC", "Precision", "Recall", "F1"],
           ["Predict all legitimate", f3(metrics["dummy_all_legit"]["pr_auc"]), "0.000", "0.000", "0.000"],
           ["Logistic regression baseline", f3(lr_m["pr_auc"]), f3(lr_m["precision"]), f3(lr_m["recall"]), f3(lr_m["f1"])],
           ["<b>LightGBM (final)</b>", "<b>%s</b>" % f3(lgb_m["pr_auc"]), "<b>%s</b>" % f3(lgb_m["precision"]),
            "<b>%s</b>" % f3(lgb_m["recall"]), "<b>%s</b>" % f3(lgb_m["f1"])]],
          [6.4, 2.7, 2.7, 2.7, 2.9]),
]

# =============== 1. Problem formulation ===============
story += [
    P("1. Problem Formulation and Scope", h1),
    P("<b>Business objective.</b> Flag fraudulent card transactions quickly enough to act on them, while keeping false "
      "alarms low so legitimate customers are not blocked. Missed fraud costs money; false alarms cost customer trust and "
      "review effort."),
    table([["Item", "Definition"],
           ["Input features", "29 numeric features per transaction: V1–V28 (anonymised PCA components) and Amount. "
                              "Time is excluded (see Section 2)."],
           ["Target", "Class: 1 = fraud, 0 = legitimate. Fraud is 0.17% of transactions (about 1 in 600)."],
           ["Serving paradigm", "<b>Online</b> REST API for near real-time scoring of single transactions, plus a "
                                "<b>batch</b> CLI for back-scoring and review queues. Both use the same scoring code."],
           ["Metrics", "PR-AUC for model selection, then precision, recall and F1 at a tuned threshold. Accuracy is "
                       "reported only to show why it is not used: predicting every transaction as legitimate gives "
                       "%.2f%% accuracy and catches no fraud." % (metrics["dummy_all_legit"]["accuracy"] * 100)]],
          [3.2, 14.2]),
    Spacer(1, 4),
    P("PR-AUC is used because it ignores the huge number of true negatives and reflects the precision/recall trade-off "
      "on the rare class. ROC-AUC would look very high (%s) even for a mediocre fraud model, so it is reported but "
      "not used for decisions." % f3(lgb_m["roc_auc"])),
]

# =============== 2. Data and splitting ===============
story += [
    P("2. Data, Partitioning and Leakage Safeguards", h1),
    P("<b>Data quality.</b> The raw file has 284,807 rows, no missing or infinite values, and 1,081 exact duplicate rows "
      "(19 of them fraud). Duplicates were removed so identical rows cannot land in both train and test, leaving 283,726 "
      "rows with 473 frauds. The full analysis is in <i>notebooks/01_exploratory_data_analysis.ipynb</i>."),
    figure("eda_summary.png", 17.0,
           "Figure 1. Extreme class imbalance (left); fraud has a lower median but heavier-tailed amounts (middle); "
           "fraud is relatively more frequent in the low-volume hours (right)."),
    P("<b>Findings that shaped the design.</b>"),
] + bullets([
    "<b>Amount</b> is highly right-skewed (median 22, maximum 25,691), so it is log-transformed and scaled. Extreme values "
    "are kept because fraud has more outliers than legitimate data in 27 of 29 features.",
    "<b>Time</b> is seconds since the first transaction of the dataset. It would not mean the same thing in production, so it "
    "is dropped.",
    "<b>Features:</b> a few PCA components (V17, V14, V12, V10) separate the classes best, but no feature has a correlation "
    "with Class above 0.31 in absolute value. Non-linear models are therefore expected to beat linear ones.",
]) + [
    P("<b>Partitioning.</b> The data is cross-sectional with a very rare positive class, so a <b>stratified</b> 70/15/15 split "
      "is used. Stratification keeps the fraud rate the same in every partition, which matters when the test set has only "
      "71 frauds. The validation set is used for model selection and threshold tuning; the test set is used once."),
    table([["Partition", "Rows", "Frauds", "Fraud rate", "Used for"],
           ["Train", format(sizes["train"], ","), frauds["train"], "%.3f%%" % (100 * frauds["train"] / sizes["train"]),
            "Fitting preprocessor and models"],
           ["Validation", format(sizes["val"], ","), frauds["val"], "%.3f%%" % (100 * frauds["val"] / sizes["val"]),
            "Early stopping, model selection, threshold"],
           ["Test", format(sizes["test"], ","), frauds["test"], "%.3f%%" % (100 * frauds["test"] / sizes["test"]),
            "Final evaluation only"]],
          [2.6, 2.4, 2.0, 2.4, 8.0]),
    Spacer(1, 4),
    P("<b>Leakage safeguards.</b>"),
] + bullets([
    "The split is done <i>before</i> any fitting. The Amount log-transform and scaler are fitted on the training set only "
    "and merely applied to validation, test and inference data (<i>src/data_pipeline.py</i>).",
    "A unit test checks that the saved scaler’s mean equals the training mean, not the test mean.",
    "The decision threshold is chosen on validation data. Test data is touched once, after all choices are made.",
    "Duplicates are removed before splitting, so no row appears in two partitions.",
])

# =============== 3. Modelling ===============
best = meta["best_params"]
by_weight = tuning.groupby("class_weight")["val_pr_auc"].agg(["max", "mean"]).reindex(["none", "mild", "sqrt", "full"])
weight_value = {"none": "1", "mild": "5", "sqrt": "24.5", "full": "599"}
story += [
    P("3. Preprocessing, Baseline and Model Engineering", h1),
    P("<b>Preprocessing.</b> A scikit-learn <i>ColumnTransformer</i>: Amount goes through log(1+x) and standard scaling; "
      "V1–V28 pass through unchanged because they are already PCA outputs. The fitted object is saved to "
      "<i>artifacts/preprocessor.joblib</i>."),
    P("<b>Baseline.</b> Logistic regression with balanced class weights is an interpretable linear reference. A "
      "“predict all legitimate” dummy shows the floor."),
    P("<b>Main model.</b> LightGBM, chosen because gradient-boosted trees handle skewed, non-linear tabular data and "
      "are fast to score. A 16-setting search (leaves, minimum leaf size, class weight) was run with early stopping on "
      "validation PR-AUC. The selected model uses %d leaves, minimum leaf size %d, no class weight, and %d trees."
      % (best["num_leaves"], best["min_child_samples"], best["trees_used"])),
    P("<b>Two findings worth noting.</b> (1) With default settings LightGBM memorised the ~330 training frauds: an initial "
      "run reached training PR-AUC 0.998 but validation PR-AUC only 0.02–0.77. Stronger regularisation (leaf size "
      "≥ 50, L2 = 5, 50% column sampling) raised it to 0.85. (2) Class weighting did not help PR-AUC, as the table "
      "shows, so imbalance is handled by stratification, PR-AUC-based selection and threshold tuning instead. "
      "No oversampling is used."),
    table([["Class weight (scale_pos_weight)", "Best validation PR-AUC", "Mean over 4 settings"]] +
          [[k + " (" + weight_value[k] + ")", f3(by_weight.loc[k, "max"]), f3(by_weight.loc[k, "mean"])]
           for k in by_weight.index],
          [6.4, 5.5, 5.5]),
    Spacer(1, 3),
    P("Table 1. Effect of class weighting on the validation set. The differences between none, mild and sqrt are within "
      "noise for 71 validation frauds; the full weight clearly hurts.", small),
    P("<b>Threshold tuning.</b> The threshold with the best validation F1 is used (LightGBM: %s). F1 gives equal weight to "
      "precision and recall because no real cost figures are available. With known costs, the threshold should instead "
      "minimise expected cost (missed-fraud amount versus review cost)." % f3(meta["threshold"])),
]

rows = [["Model / threshold", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "FP", "FN"]]
for key, label in [("dummy_all_legit", "Predict all legitimate"),
                   ("logreg_default_threshold", "Logistic reg., threshold 0.5"),
                   ("logreg_tuned_threshold", "Logistic reg., tuned"),
                   ("lightgbm_default_threshold", "LightGBM, threshold 0.5"),
                   ("lightgbm_tuned_threshold", "<b>LightGBM, tuned (final)</b>")]:
    m = metrics[key]
    rows.append([label, f3(m["pr_auc"]), f3(m["roc_auc"]), f3(m["precision"]), f3(m["recall"]), f3(m["f1"]),
                 m["fp"], m["fn"]])
story += [
    Spacer(1, 3),
    table(rows, [5.2, 1.9, 1.9, 1.9, 1.7, 1.5, 1.5, 1.8]),
    Spacer(1, 3),
    P("Table 2. Test-set results (%d frauds among %s transactions). FP = false alarms, FN = missed frauds. "
      "The logistic regression at threshold 0.5 flags 1,073 legitimate transactions; tuning fixes this." %
      (frauds["test"], format(sizes["test"], ",")), small),
    Table([[Image(str(FIGURE_DIR / "pr_curve.png"), width=8.4 * cm, height=8.4 * cm * 4.5 / 6),
            Image(str(FIGURE_DIR / "confusion_lightgbm.png"), width=6.6 * cm, height=6.6 * cm * 3.5 / 4)]],
          colWidths=[9.0 * cm, 8.4 * cm]),
    P("Figure 2. Precision-recall curves on the test set (left) and the LightGBM confusion matrix (right).", small),
    P("<b>Reading the result.</b> At the tuned threshold LightGBM catches %d of %d frauds (recall %s) with %d false alarms "
      "(precision %s). The model beats the baseline on PR-AUC by %s. With only %d test frauds, each missed fraud moves "
      "recall by 1.4 points, so differences of a few points in recall or F1 are not statistically meaningful."
      % (lgb_m["tp"], frauds["test"], f3(lgb_m["recall"]), lgb_m["fp"], f3(lgb_m["precision"]),
         f3(lgb_m["pr_auc"] - lr_m["pr_auc"]), frauds["test"])),
    P("<b>Time-ordered check.</b> Because the data drifts over time (Section 5), the same pipeline was retrained on the "
      "first 70%% of transactions by time and tested on the last 15%%. PR-AUC fell from %s to %s and F1 from %s to %s "
      "(only %d test frauds). The random-split numbers above are therefore probably somewhat optimistic for future data."
      % (f3(lgb_m["pr_auc"]), f3(temporal["pr_auc"]), f3(lgb_m["f1"]), f3(temporal["f1"]), 52)),
]

art_rows = [["File", "Content", "Size"]]
for fname, desc in [("preprocessor.joblib", "Fitted ColumnTransformer (log + scaler on Amount)"),
                    ("model.joblib", "LightGBM classifier (final model)"),
                    ("baseline_model.joblib", "Logistic regression (baseline and fallback)"),
                    ("model_meta.json", "Version, thresholds, feature list, training ranges, library versions"),
                    ("drift_reference.joblib", "10,000-row training sample for drift checks")]:
    size = os.path.getsize(ARTIFACT_DIR / fname)
    art_rows.append([fname, desc, ("%.0f KB" % (size / 1024)) if size < 1024 * 1024 else ("%.1f MB" % (size / 1024 / 1024))])
story += [P("<b>Artifact serialization.</b> Models and the fitted preprocessor are saved with joblib and loaded once "
            "when the service starts. Library versions are recorded in <i>model_meta.json</i>."),
          table(art_rows, [4.6, 10.6, 2.2])]

# =============== 4. Architecture ===============
story += [
    CondPageBreak(9 * cm),
    P("4. Production System Architecture and Inference", h1),
    figure("architecture.png", 17.2,
           "Figure 3. System architecture: offline training produces versioned artifacts that the online API and the "
           "batch CLI both load. Both paths call the same Scorer class, so they cannot disagree."),
    P("<b>Online path (<i>serving/app.py</i>).</b> FastAPI with <i>GET /health</i> (status, model version, request, error "
      "and fallback counters) and <i>POST /predict</i>. The request schema (<i>serving/schemas.py</i>, Pydantic) requires "
      "29 finite numbers, requires Amount ≥ 0, rejects strings, nulls, NaN/Infinity and unknown fields, and accepts an "
      "optional <i>transaction_id</i> that is echoed back. Invalid requests get HTTP 422 with a short list of "
      "<i>field + message</i> (a custom handler was needed, because FastAPI’s default handler crashed with HTTP 500 "
      "when the body contained NaN)."),
    Table([[Image(str(FIGURE_DIR / "request_flow.png"), width=6.0 * cm, height=6.0 * cm * 1567 / 1131),
            [P("<b>Response fields.</b> <i>fraud_probability</i>, <i>is_fraud</i> (probability ≥ tuned threshold), "
               "<i>threshold</i>, <i>model_version</i>, <i>model_used</i>, <i>fallback_used</i> and <i>warnings</i> "
               "(number of features outside the training range)."),
             P("<b>Batch path (<i>serving/predict_batch.py</i>).</b> <i>python -m serving.predict_batch --input in.csv "
               "--output out.csv</i>. It checks required columns (exit code 2 if missing), keeps the record ID column "
               "(or uses row numbers), flags invalid rows instead of failing, scores all valid rows in one vectorised "
               "call, logs counts and timing, and writes <i>record_id, fraud_probability, is_fraud, status, "
               "model_used</i>."),
             P("<b>Fallback and failure handling.</b> If LightGBM raises an error, the logistic regression baseline "
               "scores the request and the response says <i>fallback_used = true</i>. If both fail the API returns "
               "HTTP 503 with a clear message instead of crashing or guessing. Both cases are covered by tests."),
             P("<i>Figure 4. Online request flow.</i>", small)]]],
          colWidths=[6.4 * cm, 11.0 * cm], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")])),
    P("<b>Testing.</b> 17 automated tests (<i>tests/</i>) cover the schema (missing, null, NaN, string, negative, extra "
      "field), score range, equality with a direct model call, API-versus-batch agreement, the leakage check, invalid-row "
      "detection and both failure modes."),
]

# =============== 5. Operations ===============
story += [
    P("5. Operational Analysis, Profiling and Drift Monitoring", h1),
    P("5.1 Empirical performance profiling", h2),
    P("Measured on a 2-vCPU cloud sandbox, with the load generator on the same machine as the server (so the numbers "
      "are conservative). One uvicorn worker, 50 warm-up and 2,000 measured requests per test using real test-set rows."),
    table([["Test", "Requests", "Errors", "Req/s", "p50 ms", "p95 ms", "p99 ms", "max ms"],
           ["API, 1 client", seq["requests"], seq["errors"], seq["requests_per_sec"], seq["p50_ms"], seq["p95_ms"],
            seq["p99_ms"], seq["max_ms"]],
           ["API, 8 concurrent clients", con["requests"], con["errors"], con["requests_per_sec"], con["p50_ms"],
            con["p95_ms"], con["p99_ms"], con["max_ms"]]],
          [4.6, 1.9, 1.5, 1.6, 1.8, 1.8, 1.8, 1.8]),
    Spacer(1, 3),
    table([["Batch scoring", "Rows", "Time", "Records/sec"],
           ["In memory (preprocess + model)", "1,000", "%s s" % batch["rows_1000"]["seconds"], format(batch["rows_1000"]["records_per_sec"], ",")],
           ["In memory", "10,000", "%s s" % batch["rows_10000"]["seconds"], format(batch["rows_10000"]["records_per_sec"], ",")],
           ["In memory", format(sizes["test"], ","), "%s s" % batch["rows_%d" % sizes["test"]]["seconds"],
            format(batch["rows_%d" % sizes["test"]]["records_per_sec"], ",")],
           ["CLI end to end (read CSV, start-up, write)", format(cli["rows"], ","), "%s s" % cli["seconds_incl_startup"],
            format(cli["records_per_sec"], ",")]],
          [7.4, 2.6, 3.0, 4.4]),
    Spacer(1, 4),
    Table([[Image(str(FIGURE_DIR / "latency.png"), width=7.4 * cm, height=7.4 * cm * 3.2 / 5.2),
            [P("<b>Interpretation.</b> A single client sees p99 below %.0f ms. Throughput stays near %.0f requests/s when "
               "8 clients are added, and latency rises about %.0f×, which means the single worker is CPU-bound and "
               "requests queue. Profiling one request showed where the time goes: sklearn’s ColumnTransformer "
               "≈ 3.5 ms, the range check ≈ 1.3 ms, LightGBM ≈ 1.0 ms, building the DataFrame ≈ 0.3 ms; "
               "the remainder is HTTP handling." % (seq["p99_ms"] + 1, con["requests_per_sec"],
                                                    con["p50_ms"] / seq["p50_ms"])),
             P("<b>Scaling and cheap wins.</b> Run several uvicorn workers (throughput should scale with cores), and "
               "replace the pandas ColumnTransformer on the single-row path with a plain NumPy log-and-scale. "
               "The second change was not implemented, so its gain is an estimate.")]]],
          colWidths=[7.8 * cm, 9.6 * cm], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")])),
    P("5.2 Robustness and edge cases", h2),
    P("The checks in <i>serving/robustness_check.py</i> send malformed and extreme inputs to the API. All outcomes "
      "matched the intended behaviour. The dataset has no categorical features, so unseen categories do not apply."),
]
rob_rows = [["Case", "Result", "HTTP"]]
for r in robust:
    detail = r["detail"]
    if r["case"].startswith("Extreme"):
        result = "Scored, warning: " + str(detail[0]) if detail else "Scored"
    elif r["case"] == "Main model fails":
        result = "Scored by fallback model"
    elif r["case"] == "Both models fail":
        result = "Clear error message, no crash"
    elif r["expected"].startswith("422"):
        result = "Rejected with field-level error"
    elif r["case"].startswith("Batch"):
        result = "3 bad rows flagged, 3 scored"
    elif r["case"] == "GET /health":
        result = "Status ok"
    else:
        result = "Scored"
    rob_rows.append([r["case"], result, r["status"]])
story += [table(rob_rows, [7.0, 8.2, 2.2]), Spacer(1, 3),
          P("Extreme values are scored rather than rejected, because a real out-of-range transaction should still get a "
            "decision. The warning lets monitoring count how often it happens. Missing values are rejected on purpose: "
            "silently imputing the features of a fraud model would hide upstream data problems.", small)]

story += [P("5.3 Drift monitoring: what was measured", h2),
          P("<i>src/drift.py</i> computes the Population Stability Index (PSI, quantile bins from the reference data) and "
            "the Kolmogorov–Smirnov statistic for every feature. Common PSI rules of thumb are used: &lt; 0.10 stable, "
            "0.10–0.25 warning, &gt; 0.25 alert. Three scenarios were run against the training reference:"),
          table([["Scenario", "Features in alert", "Features in warning", "Max PSI", "Max KS", "Most shifted"],
                 ["A. Held-out test data (same period)", drift["A_holdout_test"]["features_alert"],
                  drift["A_holdout_test"]["features_warning"], f3(drift["A_holdout_test"]["max_psi"]),
                  f3(drift["A_holdout_test"]["max_ks"]), "none"],
                 ["B. Simulated shift: Amount × 2.5, V14 − 1, V17 + 1", drift["B_simulated_shift"]["features_alert"],
                  drift["B_simulated_shift"]["features_warning"], f3(drift["B_simulated_shift"]["max_psi"]),
                  f3(drift["B_simulated_shift"]["max_ks"]), "V17, V14, Amount"],
                 ["C. Natural: second half of the 2 days vs first half", drift["C_late_vs_early_half"]["features_alert"],
                  drift["C_late_vs_early_half"]["features_warning"], f3(drift["C_late_vs_early_half"]["max_psi"]),
                  f3(drift["C_late_vs_early_half"]["max_ks"]), "V1, V3, V28"]],
                [6.2, 2.0, 2.2, 1.6, 1.6, 3.8]),
          Spacer(1, 3),
          P("The detector is quiet on same-period data (A) and finds exactly the three injected shifts (B). Scenario C is "
            "the important caveat: even within two days, 8 features exceed PSI 0.25, so a fixed PSI threshold would "
            "alert constantly if the reference were a different time of day. This is why the plan below compares like "
            "with like and calibrates thresholds on real variation.")]

mon_rows = [["Signal", "How it is measured", "Warn", "Alert / action"],
            ["Feature drift", "PSI per feature, daily window of at least 10,000 transactions vs training reference, "
                              "compared at the same hours of day", "PSI > 0.10",
             "PSI > 0.25 on 3 or more features, or on any of the top 5 important features"],
            ["Feature drift (distribution shape)", "KS statistic per feature (p-values are not used: with large samples "
                                                   "they are always tiny)", "KS > 0.10", "KS > 0.20 on 3 or more features"],
            ["Score drift", "PSI of the fraud-probability distribution; share of transactions flagged "
                            "(test-set flag rate is %.2f%%)" % (100 * (lgb_m["tp"] + lgb_m["fp"]) / sizes["test"]),
             "PSI > 0.10", "PSI > 0.25, or flag rate outside 0.5×–2× of baseline for 24 h"],
            ["Input quality", "Share of HTTP 422 responses; share of requests with out-of-range warnings", "422 > 1%",
             "422 > 5% for 15 min (upstream schema change); out-of-range > 5%"],
            ["Model quality (labels arrive late)", "Weekly PR-AUC and recall at fixed precision on confirmed fraud/chargebacks",
             "PR-AUC below %s (−5%%)" % f3(0.95 * lgb_m["pr_auc"]),
             "PR-AUC below %s (−10%%) for 2 weeks: automatic retraining" % f3(0.90 * lgb_m["pr_auc"])],
            ["Latency", "p50 / p95 / p99 per minute from request logs", "p99 > 30 ms",
             "p99 > 50 ms for 5 min: page on-call, scale out workers"],
            ["Errors and fallbacks", "5xx rate; fallback rate (<i>fallbacks</i> counter in /health)", "Any fallback for 5 min",
             "5xx > 0.5%, or fallback > 5% of requests: page on-call"],
            ["Throughput / saturation", "Requests per second, CPU, queue wait", "CPU > 70%", "CPU > 85% for 10 min: add workers"]]
story += [P("5.4 Operational monitoring blueprint", h2),
          P("Starting thresholds below are proposals, to be calibrated on a few weeks of production data before they are "
            "allowed to page anyone."),
          table(mon_rows, [3.0, 6.2, 2.5, 5.7]), Spacer(1, 4),
          P("<b>Retraining policy.</b> Retraining is triggered by (a) the model-quality rule above, or (b) feature-drift "
            "alerts on 3 or more features on 3 consecutive days. The pipeline is <i>python -m src.train</i> on a rolling "
            "window of recent labelled data with a time-ordered validation split. The new model runs in shadow mode "
            "next to the current one and is promoted only if its PR-AUC and recall at fixed precision are at least as "
            "good on the most recent labelled week. The previous artifacts stay available for rollback.")]

story += [P("5.5 Fallback and reliability", h2),
          table([["Failure", "Behaviour", "Evidence"],
                 ["Malformed request", "HTTP 422 with field-level message; service keeps running", "12 API edge-case checks, unit tests"],
                 ["LightGBM scoring error", "Logistic regression scores the request; <i>fallback_used = true</i>; fallback counter rises",
                  "Robustness check, unit test"],
                 ["Both models fail", "HTTP 503 with a clear message; error counter rises; caller can apply its own default "
                                      "rule (for example, step-up authentication)", "Robustness check, unit test"],
                 ["Invalid rows in a batch", "Row written with <i>invalid_input</i>; other rows are scored; run finishes", "Batch CLI test"],
                 ["Missing columns in a batch file", "Clear error and exit code 2; nothing is written", "Manual check"]],
                [4.2, 9.2, 4.0])]

# =============== 6. Repository ===============
story += [
    P("6. Code Repository and Reproducibility", h1),
    P('<b>Repository:</b> <link href="%s" color="blue">%s</link>' % (args.repo, args.repo)),
    P("The repository contains all source code, a pinned <i>requirements.txt</i>, the trained artifacts, unit tests, and a "
      "README with run commands. The dataset itself is not committed; <i>scripts/fetch_data.py</i> downloads it."),
    table([["Step", "Command"],
           ["Install", "pip install -r requirements.txt"],
           ["Get data", "python scripts/fetch_data.py"],
           ["Train and evaluate", "python -m src.train"],
           ["Run tests", "python -m pytest -q"],
           ["Start API", "uvicorn serving.app:app --port 8000"],
           ["Score a file", "python -m serving.predict_batch --input data/sample_batch.csv --output predictions.csv"],
           ["Benchmark / robustness / drift", "python -m serving.benchmark;  python -m serving.robustness_check;  python -m src.drift"]],
          [4.4, 13.0]),
    Spacer(1, 4),
    P("Training is seeded (seed 42) and uses a fixed split, so results are repeatable on the same library versions."),
    P("7. Limitations and Future Work", h1),
] + bullets([
    "<b>Small positive class.</b> The test set has %d frauds, so recall and F1 have wide uncertainty. Confidence intervals "
    "or repeated cross-validation would quantify this." % frauds["test"],
    "<b>Optimistic split.</b> The random stratified split gives higher scores than the time-ordered check "
    "(PR-AUC %s vs %s). A production evaluation should use forward-in-time validation." % (f3(lgb_m["pr_auc"]), f3(temporal["pr_auc"])),
    "<b>Anonymised features.</b> Drift can be detected but not explained, and there are no categorical features to test "
    "unseen-category handling.",
    "<b>Threshold costs.</b> F1 is a stand-in for real costs. A cost-weighted threshold needs the loss per missed fraud "
    "and the cost per review.",
    "<b>Benchmark conditions.</b> Latency was measured with the load generator on the same 2-vCPU machine. Production "
    "numbers need a separate load generator and the real deployment hardware.",
    "<b>Not done:</b> containerisation (optional in the brief), automatic alerting infrastructure (the plan is specified "
    "but not wired to a monitoring stack), and the NumPy fast path for single-row preprocessing.",
])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#718096"))
    canvas.drawString(1.8 * cm, 1.0 * cm, "Mini Production ML System: Fraud Detection  |  %s (%s)" % (args.name, args.student_id))
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, "Page %d" % doc.page)
    canvas.restoreState()


out_name = "MLME_Assignment_%s_%s.pdf" % (args.student_id, args.name.replace(" ", "_"))
out_path = ROOT / "reports" / out_name
doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.7 * cm, title="Mini Production ML System",
                        author=args.name)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", out_path)
