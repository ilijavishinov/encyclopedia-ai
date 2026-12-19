"""Prediction intervals: coverage, width & the interval score.

Scores constant-width and adaptive prediction intervals on data whose noise
grows with x: coverage overall and per bin, width, and the interval score.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
METHOD = "constant"  # constant (one global sigma) or adaptive (sigma depends on x): drawn in the top plot
LEVEL = 0.9          # nominal coverage: 0.8, 0.9, 0.95
WIDTH = 1.0          # width multiplier, 1 = the correct quantiles
GROWTH = 1.0         # how strongly the noise grows with x, 0 .. 1
N = 500
BINS = 5
SEED = 71
ALPHA = 1 - LEVEL


def mean(x):
    return 2 + 0.6 * x + 1.2 * np.sin(0.8 * x)


def sigma(x):
    return 0.3 + GROWTH * 0.3 * x


def simulate(rng):
    x = rng.uniform(0, 10, N)
    return x, mean(x) + sigma(x) * rng.normal(size=N)


def interval(x, method, width):
    """Lower and upper bound for every case: mean ± width · z · sigma."""
    spread = sigma(x) if method == "adaptive" else np.sqrt(np.mean(sigma(x) ** 2))
    half = width * norm.ppf(1 - ALPHA / 2) * spread
    return mean(x) - half, mean(x) + half


def interval_score(y, low, high):
    """Width, plus 2/alpha times the distance by which the outcome falls outside."""
    return (high - low) + 2 / ALPHA * (np.maximum(0, low - y) + np.maximum(0, y - high))


# --- compute ------------------------------------------------------------
x, y = simulate(np.random.default_rng(SEED))
bin_of = np.minimum((x * BINS / 10).astype(int), BINS - 1)
multipliers = np.linspace(0.4, 1.8, 57)
results = {}
for method in ("constant", "adaptive"):
    low, high = interval(x, method, WIDTH)
    hit = (y >= low) & (y <= high)
    results[method] = {
        "low": low, "high": high, "hit": hit,
        "bins": np.array([hit[bin_of == b].mean() for b in range(BINS)]),
        "width": np.mean(high - low),
        "score": interval_score(y, low, high).mean(),
        "curve": np.array([interval_score(y, *interval(x, method, m)).mean() for m in multipliers]),
    }

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 10), layout="constrained",
                                          height_ratios=[1.4, 1, 1])
colors = {"constant": "C3", "adaptive": "C0"}
R = results[METHOD]
order = np.argsort(x)
top.fill_between(x[order], R["low"][order], R["high"][order], color=colors[METHOD], alpha=0.2,
                 label=f"{LEVEL:.0%} interval ({METHOD})")
top.plot(x[order], mean(x[order]), "k", lw=1.5, label="predicted mean")
top.scatter(x[R["hit"]], y[R["hit"]], s=7, color="0.5", label="covered")
top.scatter(x[~R["hit"]], y[~R["hit"]], s=18, color="C7", label=f"missed ({np.sum(~R['hit'])})")
top.set(title="where do the misses fall?", xlabel="x", ylabel="y", xlim=(0, 10))
top.legend(loc="upper left", ncols=2)

for shift, (method, color) in zip((-0.18, 0.18), colors.items()):
    middle.bar(np.arange(BINS) + shift, results[method]["bins"], 0.34, color=color, label=f"{method} width")
    curve = results[method]["curve"]
    bottom.plot(multipliers, curve, color=color, lw=2.2,
                label=f"{method} width (best at {multipliers[curve.argmin()]:.2f})")
    bottom.plot(multipliers[curve.argmin()], curve.min(), "o", color=color, ms=7)
lowest = min(0.5, *results["constant"]["bins"], *results["adaptive"]["bins"])
middle.axhline(LEVEL, color="k", ls="--", lw=1.4, label="nominal")
middle.set(title="coverage in each part of the input range", xlabel="x bin", ylabel="coverage",
           ylim=(lowest - 0.02, 1.16))
middle.set_yticks(np.arange(np.ceil(lowest * 10) / 10, 1.01, 0.1))
edges = np.linspace(0, 10, BINS + 1)
middle.set_xticks(range(BINS), [f"{a:g}–{b:g}" for a, b in zip(edges, edges[1:])])
middle.legend(loc="upper right", ncols=3)
bottom.axvline(WIDTH, color="k", ls=":", lw=1.2)
bottom.set(title="interval score: lower is better", xlabel="width multiplier", ylabel="mean interval score")
bottom.legend(loc="upper right")

print(f"{'':<18}{'constant':>10}{'adaptive':>10}")
table = {"coverage (all)": [f"{r['hit'].mean():.1%}" for r in results.values()],
         "worst bin": [f"{r['bins'].min():.0%}" for r in results.values()],
         "best bin": [f"{r['bins'].max():.0%}" for r in results.values()],
         "mean width": [f"{r['width']:.3f}" for r in results.values()],
         "interval score": [f"{r['score']:.3f}" for r in results.values()]}
for label, (constant, adaptive) in table.items():
    print(f"{label:<18}{constant:>10}{adaptive:>10}")
plt.show()
