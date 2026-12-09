"""Regenerate fig10 as a single-panel attribution heatmap (Markov-proof cross-season result).
Values are the Spearman(D_OUT(A), xG(B)) matrix already computed by 15_cross_season.py (logged);
no refitting. Usage: python -I 15b_cross_season_fig.py
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = ROOT / "figures"
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})

labels = ["18/19", "19/20", "20/21", "23/24"]
# Spearman(D_OUT(train A), observed per-touch xG(test B)) from 15_cross_season.py
Sp = np.array([
    [0.745, 0.745, 0.891, 0.879],
    [0.721, 0.661, 0.818, 0.855],
    [0.588, 0.600, 0.818, 0.794],
    [0.685, 0.733, 0.855, 0.818],
])
n = len(labels)
off = Sp[~np.eye(n, dtype=bool)]

fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(Sp, cmap="Blues", vmin=Sp.min(), vmax=Sp.max())
ax.set_xticks(range(n)); ax.set_xticklabels(labels); ax.set_yticks(range(n)); ax.set_yticklabels(labels)
ax.set_xlabel("test season $B$"); ax.set_ylabel("train season $A$")
ax.set_title("Attribution transfers across seasons\n"
             r"Spearman($D_{\mathrm{OUT}}(A)$, per-touch xG$(B)$)"
             f"  (off-diagonal mean {off.mean():+.2f})")
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{Sp[i, j]:.2f}", ha="center", va="center", fontsize=11,
                color="white" if Sp[i, j] > 0.78 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.savefig(FIGDIR / "fig10_cross_season.pdf"); fig.savefig(FIGDIR / "fig10_cross_season.png")
plt.close(fig)
print(f"diagonal mean {np.diag(Sp).mean():+.3f} | off-diagonal mean {off.mean():+.3f} | "
      f"off-diagonal positive {int((off > 0).sum())}/{n*(n-1)}")
print(f"written {FIGDIR/'fig10_cross_season.png'}")
