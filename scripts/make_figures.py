"""Create the diagrams and extra charts used in the report.

Run from the repo root (after training and benchmarking):  python scripts/make_figures.py
"""
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import FIGURE_DIR, REPORT_DIR  # noqa: E402
from src.data_pipeline import clean_data, load_data  # noqa: E402

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"

ARCHITECTURE = """
digraph G {
  rankdir=TB; nodesep=0.3; ranksep=0.5; fontname="Helvetica"; compound=true; newrank=true;
  node [shape=box, style="rounded,filled", fillcolor="#edf2f7", color="#4a5568", fontname="Helvetica", fontsize=12];
  edge [color="#4a5568", fontname="Helvetica", fontsize=10];

  subgraph cluster_train { label="Offline training  (python -m src.train)"; style="rounded"; color="#2b6cb0"; fontsize=13;
    {rank=same;
      raw [label="creditcard.csv\\n284,807 rows"];
      clean [label="Drop duplicates\\n+ stratified split\\n70 / 15 / 15"];
      fit [label="Fit preprocessor\\non TRAIN only"];
      models [label="Train LogReg baseline\\n+ LightGBM search\\n(validation PR-AUC)"];
      thr [label="Tune threshold\\n(validation F1)"];
      ev [label="Evaluate once\\non TEST"];
    }
    raw -> clean -> fit -> models -> thr -> ev;
  }

  art [shape=cylinder, fillcolor="#fefcbf", label="artifacts/\\npreprocessor.joblib  model.joblib\\nbaseline_model.joblib\\nmodel_meta.json  drift_reference.joblib"];
  thr -> art [label="  serialize"];

  subgraph cluster_serve { label="Serving"; style="rounded"; color="#dd6b20"; fontsize=13;
    api [label="Online: FastAPI\\n/health   /predict\\nPydantic validation"];
    batch [label="Batch: predict_batch.py\\nCSV in, CSV out\\nwith record IDs"];
    scorer [label="Scorer\\npreprocess -> LightGBM -> threshold\\nfallback: LogReg baseline", fillcolor="#feebc8"];
    api -> scorer; batch -> scorer;
  }
  art -> scorer [label="  load once"];

  subgraph cluster_mon { label="Monitoring"; style="rounded"; color="#718096"; fontsize=13;
    logs [label="Request logs and metrics\\nlatency, errors, fallbacks"];
    drift [label="Drift checks\\nPSI + KS vs reference"];
    alert [label="Alerts / retraining trigger", fillcolor="#fed7d7"];
    logs -> alert; drift -> alert;
  }
  scorer -> logs; scorer -> drift [label="  inputs, scores"];
  art -> drift [label="  reference sample", style=dashed];
}
"""

REQUEST_FLOW = """
digraph F {
  rankdir=TB; nodesep=0.3; ranksep=0.35; fontname="Helvetica";
  node [shape=box, style="rounded,filled", fillcolor="#edf2f7", color="#4a5568", fontname="Helvetica", fontsize=11];
  edge [color="#4a5568", fontname="Helvetica", fontsize=10];

  client [label="POST /predict  (JSON)", fillcolor="#bee3f8"];
  valid [shape=diamond, fillcolor="#fefcbf", label="Schema valid?\\n29 finite numbers,\\nAmount >= 0"];
  r422 [label="HTTP 422\\nfield + message", fillcolor="#fed7d7"];
  prep [label="Preprocess\\n(fitted scaler from training)"];
  main [shape=diamond, fillcolor="#fefcbf", label="LightGBM\\nscores OK?"];
  fb [shape=diamond, fillcolor="#fefcbf", label="LogReg fallback\\nscores OK?"];
  r503 [label="HTTP 503\\nclear error", fillcolor="#fed7d7"];
  thr [label="Apply tuned threshold\\n+ out-of-range warnings"];
  resp [label="HTTP 200\\nprobability, is_fraud,\\nmodel_used, fallback_used", fillcolor="#c6f6d5"];

  client -> valid; valid -> r422 [label="no"]; valid -> prep [label="yes"];
  prep -> main; main -> thr [label="yes"]; main -> fb [label="no"];
  fb -> thr [label="yes"]; fb -> r503 [label="no"]; thr -> resp;
}
"""


def draw(name, source):
    dot_path = FIGURE_DIR / (name + ".dot")
    dot_path.write_text(source)
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot_path), "-o", str(FIGURE_DIR / (name + ".png"))],
                   check=True)
    dot_path.unlink()


def eda_figure():
    df = clean_data(load_data())
    df["Hour"] = (df["Time"] // 3600) % 24
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    counts = df["Class"].value_counts().sort_index()
    axes[0].bar(["Legitimate", "Fraud"], counts.values, color=[BLUE, ORANGE])
    axes[0].set_yscale("log")
    axes[0].set_title("Class counts (log scale)")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, format(v, ","), ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(100, 2e6)

    data = [np.log1p(df[df.Class == c]["Amount"]) for c in (0, 1)]
    box = axes[1].boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], [BLUE, ORANGE]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_xticks([1, 2], ["Legitimate", "Fraud"])
    axes[1].set_ylabel("log(1 + Amount)")
    axes[1].set_title("Amount by class")

    rate = df.groupby("Hour")["Class"].mean() * 100
    axes[2].bar(rate.index, rate.values, color=BLUE)
    axes[2].set_xlabel("Hour (relative to first transaction)")
    axes[2].set_ylabel("Fraud rate (%)")
    axes[2].set_title("Fraud rate by hour")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "eda_summary.png", dpi=170)
    plt.close()


def latency_figure():
    results = json.load(open(REPORT_DIR / "benchmark_results.json"))["api"]
    labels = ["p50", "p95", "p99"]
    seq = [results["sequential"][k + "_ms"] for k in labels]
    con = [results["concurrent_8_clients"][k + "_ms"] for k in labels]
    x = np.arange(3)
    plt.figure(figsize=(5.2, 3.2))
    bars1 = plt.bar(x - 0.2, seq, 0.4, label="1 client (sequential)", color=BLUE)
    bars2 = plt.bar(x + 0.2, con, 0.4, label="8 concurrent clients", color=ORANGE)
    for bars in (bars1, bars2):
        for b in bars:
            plt.text(b.get_x() + b.get_width() / 2, b.get_height(), format(b.get_height(), ".1f"),
                     ha="center", va="bottom", fontsize=8)
    plt.xticks(x, labels)
    plt.ylabel("Latency (ms)")
    plt.title("/predict latency percentiles")
    plt.legend(fontsize=8, frameon=False)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "latency.png", dpi=170)
    plt.close()


if __name__ == "__main__":
    draw("architecture", ARCHITECTURE)
    draw("request_flow", REQUEST_FLOW)
    eda_figure()
    latency_figure()
    print("figures written to", FIGURE_DIR)
