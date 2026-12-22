"""Figures for the benchmark: correct digits per dataset and per strategy."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STRATEGIES = [
    ("lm_start1_digits", "LM, far start"),
    ("trf_start1_digits", "TRF, far start"),
    ("lm_start2_digits", "LM, near start"),
    ("multistart_digits", "Multi-start LM"),
    ("de_lm_digits", "DE + LM"),
]

results = json.loads(Path(sys.argv[1]).read_text())
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

order = {"Lower": 0, "Average": 1, "Higher": 2}
results.sort(key=lambda r: (order.get(r["difficulty"], 9), r["dataset"]))
names = [r["dataset"] for r in results]

# Figure 1 - heatmap of correct digits
mat = np.array([[r[k] for k, _ in STRATEGIES] for r in results], float)
fig, ax = plt.subplots(figsize=(7.2, 9.0))
im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=12, aspect="auto")
ax.set_xticks(range(len(STRATEGIES)))
ax.set_xticklabels([lbl for _, lbl in STRATEGIES], rotation=30, ha="right")
ax.set_yticks(range(len(names)))
ax.set_yticklabels([f"{r['dataset']}  (p={r['n_params']}, {r['difficulty'].lower()})"
                    for r in results], fontsize=8)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, "fail" if v < 1 else f"{v:.1f}", ha="center", va="center",
                fontsize=7, color="black")
ax.set_title("Correct digits in the worst-estimated parameter\n"
             "NIST StRD nonlinear regression suite, 27 datasets", fontsize=11)
fig.colorbar(im, ax=ax, label="correct digits (log relative error)", shrink=0.6)
fig.tight_layout()
fig.savefig(out_dir / "digits_heatmap.png", dpi=160)
plt.close(fig)

# Figure 2 - how many datasets each strategy solves to a given accuracy
fig, ax = plt.subplots(figsize=(7.2, 4.4))
thresholds = np.arange(0.0, 12.1, 0.25)
for k, lbl in STRATEGIES:
    vals = np.array([r[k] for r in results], float)
    ax.plot(thresholds, [(vals >= t).sum() for t in thresholds], label=lbl, lw=2)
ax.set_xlabel("required correct digits")
ax.set_ylabel("datasets meeting the requirement (of 27)")
ax.set_title("Accuracy achieved across the suite")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(out_dir / "accuracy_profile.png", dpi=160)
plt.close(fig)

print("wrote", out_dir / "digits_heatmap.png", "and", out_dir / "accuracy_profile.png")
