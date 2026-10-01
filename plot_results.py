"""Make summary charts from results/model_comparison_summary.csv (no model runs needed)."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES_DIR, RESULTS_DIR

df = pd.read_csv(os.path.join(RESULTS_DIR, "model_comparison_summary.csv"))
stats = (df.groupby("model")[["accuracy", "far", "frr", "test_duration_seconds"]]
         .agg(["mean", "std"])
         .sort_values(("accuracy", "mean"), ascending=False))
models = list(stats.index)
os.makedirs(FIGURES_DIR, exist_ok=True)

print(stats.round(2).to_string())

# 1. Mean accuracy with run-to-run spread
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(models, stats[("accuracy", "mean")], yerr=stats[("accuracy", "std")],
       capsize=4, color="#3b6fb6")
for x, v in enumerate(stats[("accuracy", "mean")]):
    ax.text(x, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 105)
ax.set_title("Mean verification accuracy over 10 runs (1,000 LFW pairs each)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "summary-accuracy.png"), dpi=150)

# 2. The two kinds of error side by side
fig, ax = plt.subplots(figsize=(7, 4))
x = range(len(models))
w = 0.38
ax.bar([i - w / 2 for i in x], stats[("far", "mean")], w, label="FAR (impostor accepted)",
       color="#c0504d")
ax.bar([i + w / 2 for i in x], stats[("frr", "mean")], w, label="FRR (genuine rejected)",
       color="#7f9cc0")
ax.set_xticks(list(x), models)
ax.set_ylabel("Error rate (%)")
ax.set_title("False acceptance vs. false rejection at default thresholds")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "summary-far-frr.png"), dpi=150)

print(f"\nCharts saved to '{FIGURES_DIR}/'")
