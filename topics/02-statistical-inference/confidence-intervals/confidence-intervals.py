"""Confidence intervals: how often does the net catch the true mean?

Repeats an experiment thousands of times, builds an interval from each sample and
counts how many of the intervals contain the true mean.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t

# --- knobs (same as on the page) ---------------------------------------
N = 5                    # sample size of one experiment
CONFIDENCE = 0.95        # 0.8, 0.9, 0.95, 0.99
POPULATION = "normal"    # normal, exponential, uniform (all with mean 0 and sigma 1)
USE_T = True             # True: t quantile, False: z quantile
SIGMA_KNOWN = False      # True: use the true sigma = 1 and the z quantile
EXPERIMENTS = 10_000
SEED = 2

TRUE_MEAN = 0.0
POPULATIONS = {
    "normal": lambda rng, shape: rng.normal(0, 1, shape),
    "exponential": lambda rng, shape: rng.exponential(1, shape) - 1,
    "uniform": lambda rng, shape: rng.uniform(-np.sqrt(3), np.sqrt(3), shape),
}


def interval(x):
    """One confidence interval for the mean per row of x."""
    n, tail = x.shape[1], (1 - CONFIDENCE) / 2
    center = x.mean(axis=1)
    if SIGMA_KNOWN:
        spread, multiplier = 1.0, norm.ppf(1 - tail)
    else:
        spread = np.sqrt(((x - center[:, None]) ** 2).sum(axis=1) / (n - 1))
        multiplier = t.ppf(1 - tail, n - 1) if USE_T else norm.ppf(1 - tail)
    half_width = multiplier * spread / np.sqrt(n)
    return center - half_width, center, center + half_width


# --- compute ------------------------------------------------------------
x = POPULATIONS[POPULATION](np.random.default_rng(SEED), (EXPERIMENTS, N))
low, center, high = interval(x)
hit = (low <= TRUE_MEAN) & (TRUE_MEAN <= high)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 6), width_ratios=[1.5, 1], layout="constrained")
row = np.arange(60)
for caught, color, label in [(True, "C0", "contains the true mean"), (False, "C7", "misses it")]:
    r = row[hit[:60] == caught]
    left.hlines(r, low[r], high[r], color=color, lw=2, label=label)
    left.plot(center[r], r, "o", color=color, ms=3.5)
left.vlines(TRUE_MEAN, -1, 60, color="k", lw=1.5)
reach = min(8, 1.08 * max(1.2, abs(low[:60]).max(), abs(high[:60]).max()))
left.set(title="the first 60 intervals", xlabel="value", ylabel="experiment",
         xlim=(-reach, reach), ylim=(-1, 66))
left.legend(ncols=2, loc="upper center")

experiments = np.arange(1, EXPERIMENTS + 1)
right.plot(experiments, np.cumsum(hit) / experiments, label="coverage so far")
right.axhline(CONFIDENCE, color="k", ls="--", label=f"promised {CONFIDENCE:.0%}")
right.set(title="share of intervals that contain the true mean", xlabel="number of experiments", xscale="log",
          ylim=(min(0.7, hit.mean() - 0.1), 1.01))
right.legend(loc="lower right")

tail = (1 - CONFIDENCE) / 2
print(f"z multiplier       {norm.ppf(1 - tail):.3f}")
print(f"t multiplier       {t.ppf(1 - tail, N - 1):.3f}   ({N - 1} degrees of freedom)")
print(f"average width      {np.mean(high - low):.2f}")
print(f"coverage           {hit.mean():.1%} of {EXPERIMENTS} intervals, promised {CONFIDENCE:.0%}")
plt.show()
