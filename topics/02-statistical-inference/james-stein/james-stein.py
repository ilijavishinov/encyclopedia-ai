"""James-Stein estimator and shrinkage.

Shrinks several noisy means toward a common point and shows that the total error falls,
on simulated groups or on the batting averages of 18 baseball players from 1970.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, poisson

# --- knobs (same as on the page) ---------------------------------------
DATA = "simulated"  # simulated (noise sd 1), baseball
TARGET = "average"  # average, zero
P = 12            # number of groups
TAU = 1.0         # spread of the true means
OFFSET = 0.0      # extra value for one exceptional group
POSITIVE_PART = True  # never shrink past the target
REPEATS = 4000
SEED = 8

# Efron & Morris (1975): hits in the first 45 at-bats, and average over the rest of the season
HITS = [18, 17, 16, 15, 14, 14, 13, 12, 11, 11, 10, 10, 10, 10, 10, 9, 8, 7]
LATER = [.346, .298, .276, .222, .273, .270, .263, .210, .269, .230, .264, .256, .303, .264, .226, .285, .316,
         .200]


def james_stein(x, noise_var):
    """Shrink every row of x toward the target by a fraction the row itself decides."""
    average = TARGET == "average"
    m = x.mean(-1, keepdims=True) if average else 0.0
    spread = ((x - m) ** 2).sum(-1, keepdims=True)
    keep = 1 - max(0, x.shape[-1] - (3 if average else 2)) * noise_var / np.maximum(spread, 1e-12)
    if POSITIVE_PART:
        keep = np.maximum(keep, 0)
    return m + keep * (x - m), keep


def exact_risk(distance, p):
    """Expected error per group without the positive part, for truths at this rms distance."""
    k = p - (3 if TARGET == "average" else 2)
    if k <= 0:
        return np.ones_like(distance)
    half = p * distance[:, None] ** 2 / 2
    j = np.arange(1500)               # E[1/spread] is an average over a Poisson number of extra pairs
    return (p - k**2 * (poisson.pmf(j, half) / (k + 2 * j)).sum(1)) / p


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
if DATA == "baseball":
    TARGET = "average"
    truth, x = np.array(LATER), np.array(HITS) / 45
    noise_var = x.mean() * (1 - x.mean()) / 45          # binomial variance of an average over 45 tries
else:
    z = norm.ppf((np.arange(P) + 0.5) / P)
    truth = TAU * (z / z.std() if P > 1 else np.ones(1))
    truth[-1] += OFFSET
    x, noise_var = truth + rng.normal(size=P), 1.0
    repeats, _ = james_stein(truth + rng.normal(size=(REPEATS, P)), 1.0)
    risk = ((repeats - truth) ** 2).mean(0)
shrunk, keep = james_stein(x, noise_var)
own_error, new_error = (x - truth) ** 2, (shrunk - truth) ** 2
p = len(x)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["lines", "lines"], ["total", "each"]], figsize=(9, 7), height_ratios=[1.3, 1],
                             layout="constrained")
for j in range(p):
    special = DATA == "simulated" and OFFSET > 0 and j == p - 1
    ax["lines"].plot([x[j], shrunk[j]], [2, 1], color="C7" if special else "C0", lw=1.3)
    ax["lines"].plot([shrunk[j], truth[j]], [1, 0], color="C7" if special else "0.6", lw=1, ls=":")
for values, y, color in [(x, 2, "C1"), (shrunk, 1, "C0"), (truth, 0, "C2")]:
    ax["lines"].plot(values, np.full(p, y), "o", color=color, ms=7)
ax["lines"].axvline(x.mean() if TARGET == "average" else 0, color="k", ls="--", lw=1)
ax["lines"].set(yticks=[2, 1, 0], yticklabels=["measured", "shrunk", "truth"],
                title=f"fraction kept: {keep[0]:.0%}",
                xlabel="batting average" if DATA == "baseball" else "value")
group = np.arange(1, p + 1)
if DATA == "baseball":
    kept = np.linspace(0, 1, 200)
    total = [((x.mean() + k * (x - x.mean()) - truth) ** 2).sum() for k in kept]
    ax["total"].plot(kept, total)
    ax["total"].plot(keep[0], new_error.sum(), "o", color="C0", ms=8)
    ax["total"].plot(1, own_error.sum(), "o", color="C1", ms=8)
    ax["total"].set(title="total squared error", xlabel="fraction of each deviation kept", ylim=(0, None))
    ax["each"].bar(group - 0.2, np.sqrt(own_error), 0.4, color="C1", label="own average")
    ax["each"].bar(group + 0.2, np.sqrt(new_error), 0.4, color="C0", label="James-Stein")
    ax["each"].set(title="each player's error", xlabel="player")
    ax["each"].legend()
else:
    distance = np.sqrt(((truth - (truth.mean() if TARGET == "average" else 0)) ** 2).mean())
    d = np.linspace(0, max(5, 1.1 * distance), 120)
    ax["total"].axhline(1, color="C1", lw=2, label="usual estimate")
    ax["total"].plot(d, exact_risk(d, p), color="C0", lw=2, label="James-Stein (exact, no positive part)")
    ax["total"].plot(d, d**2 / (1 + d**2), "k--", lw=1, label="best fixed shrinkage")
    ax["total"].plot(distance, risk.mean(), "o", color="C0", ms=8)
    ax["total"].set(title="expected error per group", xlabel="rms distance of the truths from the target",
                    ylim=(0, 1.2))
    ax["total"].legend(loc="lower right")
    ax["each"].bar(group, risk, color=["C7" if OFFSET > 0 and j == p else "C0" for j in group])
    ax["each"].axhline(1, color="C1", lw=2)
    ax["each"].set(title=f"each group's own error ({REPEATS} repeats)", xlabel="group, sorted by true mean")

print(f"this dataset: total squared error {own_error.sum():.4f} -> {new_error.sum():.4f} "
      f"({own_error.sum() / new_error.sum():.1f} times smaller)")
print(f"fraction of each deviation kept: {keep[0]:.0%}")
if DATA == "baseball":
    print(f"players improved: {(new_error < own_error).sum()} of {p}")
else:
    print(f"expected error per group: usual 1, James-Stein {risk.mean():.3f}, worst group {risk.max():.2f}")
plt.show()
