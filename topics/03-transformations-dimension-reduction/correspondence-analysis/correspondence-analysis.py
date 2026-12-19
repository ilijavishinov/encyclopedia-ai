"""Correspondence analysis: a map of a contingency table.

Measures how far every cell of a table of counts is from independence, and
uses the SVD of those surprises to place rows and columns on one map.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
TABLE = "hair and eyes"   # hair and eyes, smoking, gradient
BLEND = 0.0               # 0 = the real table, 1 = fully independent rows and columns
SCALING = "symmetric"     # symmetric, rows (columns become the corners of the map)
MULTIPLY = 1              # 10 = same percentages, ten times as many people

steps = np.arange(8)
TABLES = {                # name: (row names, column names, counts)
    "hair and eyes": (["black hair", "brown hair", "red hair", "blond hair"],
                      ["brown eyes", "blue eyes", "hazel eyes", "green eyes"],
                      [[68, 20, 15, 5], [119, 84, 54, 29], [26, 17, 14, 14], [7, 94, 10, 16]]),
    "smoking": (["senior managers", "junior managers", "senior employees", "junior employees", "secretaries"],
                ["none", "light", "medium", "heavy"],
                [[4, 2, 3, 2], [4, 3, 7, 4], [25, 10, 12, 4], [18, 24, 33, 13], [10, 6, 7, 2]]),
    "gradient": ([f"site {i + 1}" for i in steps], [f"sp. {c}" for c in "ABCDEFGH"],
                 np.round(60 * np.exp(-((steps[:, None] - steps) ** 2) / 4))),
}

# --- compute ------------------------------------------------------------
row_names, col_names, counts = TABLES[TABLE]
counts = np.array(counts, float) * MULTIPLY
n = counts.sum()
P = counts / n
r, c = P.sum(1), P.sum(0)                           # row and column shares
expected = np.outer(r, c)                           # what independence predicts
P = (1 - BLEND) * P + BLEND * expected
S = (P - expected) / np.sqrt(expected)              # surprise of each cell

U, sigma, Vt = np.linalg.svd(S, full_matrices=False)
keep = min(S.shape) - 1                             # the last axis is always empty
U, sigma, V = U[:, :keep], sigma[:keep], Vt[:keep].T
flip = np.where(V[0] > 0, -1, 1)                    # the sign of an axis is arbitrary: first column on the left
rows = U * flip * sigma / np.sqrt(r)[:, None]
cols = V * flip / np.sqrt(c)[:, None] * (sigma if SCALING == "symmetric" else 1)

inertia = (S**2).sum()
share = sigma**2 / inertia if inertia > 1e-15 else np.zeros(keep)
chi_square, dof = n * inertia, (len(r) - 1) * (len(c) - 1)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["table", "table"], ["map", "bars"]], figsize=(9, 8.2), width_ratios=[3, 1],
                             height_ratios=[1, 1.7], layout="constrained")
surprise = S * np.sqrt(n)                           # in units of the typical noise of a cell
ax["table"].imshow(surprise, cmap="RdBu_r", vmin=-11, vmax=11, aspect="auto")
for i, j in np.ndindex(*S.shape):
    ax["table"].text(j, i, f"{P[i, j] * n:.0f} ({surprise[i, j]:+.1f})", ha="center", va="center", size=8)
ax["table"].set_xticks(range(len(c)), col_names)
ax["table"].set_yticks(range(len(r)), row_names)
ax["table"].set_title("counts (surprise: + more than expected, − fewer)")
ax["table"].grid(False)

ax["map"].axhline(0, color="0.6", lw=1)
ax["map"].axvline(0, color="0.6", lw=1)
ax["map"].scatter(*rows[:, :2].T, s=800 * r, color="C0", alpha=0.85, label="rows (size = share)")
ax["map"].scatter(*cols[:, :2].T, marker="s", s=45, color="C1", label="columns")
for names, points, color in [(row_names, rows, "C0"), (col_names, cols, "C1")]:
    for name, p in zip(names, points):
        ax["map"].annotate(name, p[:2], xytext=(9, 4), textcoords="offset points", color=color, weight="bold", size=8.5)
ax["map"].set(title=f"map ({SCALING} scaling)", xlabel=f"axis 1 ({share[0]:.0%} of inertia)",
              ylabel=f"axis 2 ({share[1]:.0%})", aspect="equal", adjustable="datalim")
ax["map"].margins(0.2)
ax["map"].legend(loc="best")
ax["bars"].bar(np.arange(keep) + 1, share, color="C2")
ax["bars"].set(title="share of inertia", xlabel="axis", ylim=(0, 1))

print(f"observations       {n:.0f}")
print(f"chi-square         {chi_square:.1f} with {dof} degrees of freedom, p = {chi2.sf(chi_square, dof):.2g}")
print(f"total inertia      {inertia:.4f}")
print(f"shown by two axes  {share[:2].sum():.1%}")
for name, point in zip(row_names + col_names, np.vstack([rows, cols])):
    print(f"  {name:<18}{point[0]:+.2f} {point[1]:+.2f}")
plt.show()
