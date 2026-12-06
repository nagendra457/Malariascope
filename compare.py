"""Writes results/report.md and results/comparison.png from results/summary.json."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from backend.models import DISPLAY

R = Path(__file__).resolve().parent / "results"
ms = json.loads((R / "summary.json").read_text())["models"]
if not ms: raise SystemExit("No results yet. Run train.py first.")
keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
rows = ["| Model | Acc | Prec | Recall | F1 | AUC | Params (M) | Latency (ms) | Train (s) |", "|---|---|---|---|---|---|---|---|---|"]
for m in ms:
    x = m["metrics"]
    rows.append(f"| {DISPLAY[m['name']]} | " + " | ".join(f"{x[k]:.4f}" for k in keys) +
                f" | {m['params']/1e6:.2f} | {m['latency_ms']} | {m['train_time_s']} |")
(R / "report.md").write_text("# Model comparison (test set, Parasitized = positive class)\n\n" + "\n".join(rows) + "\n")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); w = .8 / len(ms)
for i, m in enumerate(ms):
    ax[0].bar(np.arange(len(keys)) + i * w, [m["metrics"][k] for k in keys], w, label=DISPLAY[m["name"]])
    ax[1].plot(m["roc"]["fpr"], m["roc"]["tpr"], label=f"{DISPLAY[m['name']]} ({m['metrics']['roc_auc']:.3f})")
ax[0].set_xticks(np.arange(len(keys)) + .4 - w / 2); ax[0].set_xticklabels(keys); ax[0].set_ylim(.8, 1); ax[0].legend(fontsize=8)
ax[1].plot([0, 1], [0, 1], "k--", lw=.8); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].set_title("ROC"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(R / "comparison.png", dpi=150); print("Wrote results/report.md and results/comparison.png")
