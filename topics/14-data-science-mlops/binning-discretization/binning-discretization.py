"""Binning & discretization.

Replaces a number by one of B ranges and learns one level per range. Compares three ways
to choose the cut points, and shows how the error depends on the number of bins.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
RELATION = "curve"         # curve, threshold, line
METHOD = "equal width"     # equal width, equal frequency, supervised
BINS = 8
ROWS = 300
NOISE = 1.0
DATASETS = 30              # error curves are averages over this many datasets
MAX_BINS = 40
SEED = 2


def truth(x):
    if RELATION == "threshold":
        return np.where(x < 60, 0.0, 2.0)
    if RELATION == "line":
        return 0.02 * x
    return 3 / (1 + np.exp(-(x - 38) / 6)) - 0.9 / (1 + np.exp(-(x - 90) / 12))


def incomes(z):
    """Skewed column: log-normal with median 40, capped at 200 (thousand dollars)."""
    return np.minimum(200, 40 * np.exp(0.55 * z))


def tree_cuts(x, y, smallest=5):
    """Repeatedly make the cut that lowers the squared error most. x must be sorted."""
    total = np.r_[0, np.cumsum(y)]

    def best_cut(a, b):
        i = np.arange(a + smallest, b - smallest + 1)
        i = i[x[i] > x[i - 1]] if len(i) else i
        if len(i) == 0:
            return 0.0, -1, a, b
        left, right = total[i] - total[a], total[b] - total[i]
        gain = left**2 / (i - a) + right**2 / (b - i) - (total[b] - total[a])**2 / (b - a)
        return gain.max(), i[gain.argmax()], a, b

    pieces, cuts = [best_cut(0, len(x))], []
    while len(cuts) < MAX_BINS - 1:
        piece = max(pieces, key=lambda p: p[0])
        gain, i, a, b = piece
        if gain <= 0:
            break
        pieces.remove(piece)
        cuts.append((x[i - 1] + x[i]) / 2)
        pieces += [best_cut(a, i), best_cut(i, b)]
    return cuts


def cut_points(x, supervised, method, bins):
    if method == "equal width":
        return np.linspace(x[0], x[-1], bins + 1)[1:-1]
    if method == "equal frequency":
        return np.quantile(x, np.arange(1, bins) / bins)
    return np.sort(supervised[:bins - 1])


def fit_levels(x, y, cuts):
    """Average outcome per bin; an empty bin falls back to the overall mean."""
    which = np.searchsorted(cuts, x, side="right")
    rows = np.bincount(which, minlength=len(cuts) + 1)
    sums = np.bincount(which, weights=y, minlength=len(cuts) + 1)
    return np.where(rows > 0, sums / np.maximum(rows, 1), y.mean()), rows


# --- compute ------------------------------------------------------------
methods = ["equal width", "equal frequency", "supervised"]
new = incomes(norm.ppf((np.arange(400) + 0.5) / 400))          # 400 equally likely new incomes
curve = {m: np.zeros(MAX_BINS) for m in methods}
line_error = 0
for d in range(DATASETS):
    rng = np.random.default_rng(SEED + d)
    x = np.sort(incomes(rng.normal(size=ROWS)))
    y = truth(x) + NOISE * rng.normal(size=ROWS)
    supervised = tree_cuts(x, y)
    for m in methods:
        for b in range(1, MAX_BINS + 1):
            cuts = cut_points(x, supervised, m, b)
            levels, _ = fit_levels(x, y, cuts)
            curve[m][b - 1] += np.mean((levels[np.searchsorted(cuts, new, side="right")] - truth(new))**2) / DATASETS
    slope, offset = np.polyfit(x, y, 1)
    line_error += np.mean((offset + slope * new - truth(new))**2) / DATASETS
    if d == 0:
        first = x, y, cut_points(x, supervised, METHOD, BINS), (slope, offset)

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
x, y, cuts, (slope, offset) = first
levels, rows = fit_levels(x, y, cuts)
grid = np.linspace(0, 160, 600)
colors = dict(zip(methods, ["C3", "C2", "C6"]))
a.scatter(x, y, s=8, alpha=0.5)
for c in cuts:
    a.axvline(c, color="0.6", lw=0.8, ls=":")
a.plot(grid, truth(grid), "k", lw=2, label="true relation")
a.plot(grid, offset + slope * grid, "C1--", label="straight-line fit")
edges = np.r_[0, cuts, 205]
a.hlines(levels, edges[:-1], edges[1:], color=colors[METHOD], lw=3.5, label=f"{len(levels)} bins, {METHOD}")
a.set(xlim=(0, 160), ylim=np.quantile(y, [0.005, 0.995]) + [-0.3, 0.3], xlabel="income (thousand dollars)", ylabel="outcome")
a.legend(loc="lower right")

n_bins = np.arange(1, MAX_BINS + 1)
for m in methods:
    b.plot(n_bins, curve[m], color=colors[m], lw=3 if m == METHOD else 1.6, label=m)
b.axhline(line_error, color="C1", ls="--", label="straight line")
b.plot(n_bins, NOISE**2 * n_bins / ROWS, color="0.4", ls="--", lw=1.2, label="noise part σ²B/n")
b.plot(BINS, curve[METHOD][BINS - 1], "o", color=colors[METHOD], ms=8)
b.set(title=f"error on new rows, average of {DATASETS} datasets", xlabel="number of bins B", ylabel="error above noise",
      ylim=(0, 1.15 * max(curve["equal frequency"].max(), line_error)))
b.legend()

print(f"error of the straight line: {line_error:.3f}")
print(f"{'method':<17}{f'{BINS} bins':>9}{'best':>8}{'at B =':>8}")
for m in methods:
    print(f"{m:<17}{curve[m][BINS - 1]:>9.3f}{curve[m].min():>8.3f}{curve[m].argmin() + 1:>8}")
print(f"smallest bin in the left plot: {rows.min()} rows")
plt.show()
