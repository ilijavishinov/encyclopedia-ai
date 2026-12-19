"""Isotonic regression: the best curve that never goes down.

Pools neighbouring values that are in the wrong order until none are left, and
shows why the result is the tightest string under the running total.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "S-curve"   # any key of CURVES
N = 30              # number of points
NOISE = 0.2
MERGES = None       # stop after this many merges (None = until finished)
SEED = 2

CURVES = {
    "S-curve": lambda x: 1 / (1 + np.exp(-12 * (x - 0.5))),
    "sudden jump": lambda x: np.where(x < 0.6, 0.2, 0.85),
    "fast, then slow": np.sqrt,
    "up, then down": lambda x: 1 - 4 * (x - 0.5)**2,
}


def pool_adjacent_violators(y, weights=None, max_merges=None):
    """Returns the fitted values and the blocks as (first index, last index, level)."""
    weights = np.ones(len(y)) if weights is None else weights
    blocks, merges = [], 0            # each block: [first, last, total weight, level]
    for i, (value, w) in enumerate(zip(y, weights)):
        blocks.append([i, i, w, value])
        # the new block may be lower than the one before it: average the two, then look back again
        while len(blocks) > 1 and blocks[-2][3] > blocks[-1][3] and merges != max_merges:
            _, last, w2, level2 = blocks.pop()
            first, _, w1, level1 = blocks.pop()
            blocks.append([first, last, w1 + w2, (w1 * level1 + w2 * level2) / (w1 + w2)])
            merges += 1
    fit = np.concatenate([np.full(last - first + 1, level) for first, last, _, level in blocks])
    return fit, [(first, last, level) for first, last, _, level in blocks], merges


def max_min_formula(y):
    """The same answer from the explicit formula: max over starts a of min over ends b of mean(y[a..b])."""
    total = np.r_[0, np.cumsum(y)]
    n = len(y)
    return np.array([max(min((total[b + 1] - total[a]) / (b + 1 - a) for b in range(i, n))
                         for a in range(i + 1)) for i in range(n)])


# --- compute ------------------------------------------------------------
truth = CURVES[TRUTH]
x = (np.arange(N) + 0.5) / N
y = truth(x) + np.random.default_rng(SEED).normal(0, NOISE, N)
fit, blocks, merges = pool_adjacent_violators(y, max_merges=MERGES)
line = np.polyval(np.polyfit(x, y, 1), x)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.4, 1], layout="constrained")
g = np.linspace(0, 1, 500)
top.plot(g, truth(g), "--", color="C2", label="true curve")
top.plot(x, line, color="C3", lw=1.5, label="straight-line fit")
top.plot(x, y, "o", color="C0", label="data")
edges = np.r_[[first for first, _, _ in blocks], N] / N
top.stairs([level for _, _, level in blocks], edges, baseline=None, color="C6", lw=3,
           label=f"isotonic fit, {len(blocks)} blocks")
top.set(title=f"{TRUTH}, n = {N}", xlabel="x", ylabel="y")
top.legend()

# Running total, tilted so that both ends are 0. Tilting does not change which curve is convex.
total = np.r_[0, np.cumsum(y - y.mean())]
corners = [0] + [last + 1 for _, last, _ in blocks]
bottom.plot(total, "o-", color="C0", ms=4, lw=0.8, label="running total of y minus its mean")
bottom.plot(corners, total[corners], color="C6", lw=2.5, label="string from below: its slopes are the fit")
bottom.set(xlabel="number of points summed, k", ylabel="running total (tilted)")
bottom.legend()


def rms_error(values):
    return np.sqrt(np.mean((values - truth(x))**2))


print(f"pairs in wrong order   {(np.diff(y) < 0).sum()} at the start, {(np.diff(fit) < -1e-12).sum()} now")
print(f"merges, blocks left    {merges}, {len(blocks)}")
print(f"error vs true curve    raw data {rms_error(y):.3f}, isotonic {rms_error(fit):.3f}, "
      f"line {rms_error(line):.3f}")
if MERGES is None:
    print(f"max-min formula        differs from pooling by at most {abs(max_min_formula(y) - fit).max():.1e}")
plt.show()
