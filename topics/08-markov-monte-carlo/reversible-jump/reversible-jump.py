"""Reversible jump MCMC: let the sampler choose the number of parameters.

Finds how many steps a noisy staircase has. The chain adds, removes and moves
change points; the exact answer is computed by dynamic programming to check it.
"""
from math import lgamma, log, pi

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOISE = 0.8                  # known noise sd of the data
PRIOR_MEAN = 1.0             # prior mean number of change points (Poisson)
SPLIT = 1.5                  # sd of the random number u that splits a level
FORGET_CORRECTION = False    # True: leave q(u) out of the ratio (a typical bug)
STEPS = 200_000
SEED = 1
DATA_SEED = 3

N, K_MAX, LEVEL_SD = 120, 12, 2.0
TRUE_CUTS, TRUE_LEVELS = [25, 60, 90], [0.2, 1.8, 0.6, 1.5]
truth = np.repeat(TRUE_LEVELS, np.diff([0, *TRUE_CUTS, N]))
y = truth + NOISE * np.random.default_rng(DATA_SEED).normal(size=N)
total = [0.0, *np.cumsum(y).tolist()]            # total[b] - total[a] = sum of the points a .. b-1


def fit(a, b, level):
    """Log-likelihood of one segment, without the part that never changes."""
    return (2 * level * (total[b] - total[a]) - (b - a) * level**2) / (2 * NOISE**2)


def log_normal(x, sd):
    return -0.5 * (x / sd)**2 - log(sd) - 0.5 * log(2 * pi)


def log_prior(k):
    return k * log(PRIOR_MEAN) - lgamma(k + 1)   # Poisson, cut off at K_MAX


def exact_posterior():
    """p(k | data): levels integrated out, then a sum over all positions by dynamic programming."""
    a, b = np.indices((N + 1, N + 1))
    n, s = np.maximum(b - a, 1), np.subtract.outer(total, total).T
    v = NOISE**2
    segment = -0.5 * np.log(1 + n * LEVEL_SD**2 / v) + 0.5 * (s / v)**2 / (n / v + 1 / LEVEL_SD**2)
    segment[b <= a] = -np.inf
    best, result = segment[0], [segment[0, N] + log_prior(0)]
    for k in range(1, K_MAX + 1):
        best = np.logaddexp.reduce(best[:, None] + segment, axis=0)       # the last segment starts anywhere
        choices = lgamma(N) - lgamma(k + 1) - lgamma(N - k)               # log of the number of placements
        result.append(best[N] + log_prior(k) - choices)
    p = np.exp(np.array(result) - max(result))
    return p / p.sum()


# --- the chain ------------------------------------------------------------
rng = np.random.default_rng(SEED)
cuts, levels = [], [float(y.mean())]
visits, average, where = np.zeros(K_MAX + 1), np.zeros(N), np.zeros(N + 1)
trace, jumps, kept = [], 0, 0
moves = rng.integers(0, 4, STEPS)                # birth, death, shift, new level: 1/4 each
log_u = np.log(rng.random(STEPS))
for t in range(STEPS):
    k, move = len(cuts), moves[t]
    edges = [0, *cuts, N]
    if move == 0 and k < K_MAX:                  # birth: split a level with a random difference u
        c = int(rng.integers(1, N))
        while c in cuts:
            c = int(rng.integers(1, N))
        j = sum(q < c for q in cuts)
        a, b, h, u = edges[j], edges[j + 1], levels[j], SPLIT * rng.normal()
        h1, h2 = h - u * (b - c) / (b - a), h + u * (c - a) / (b - a)
        ratio = fit(a, c, h1) + fit(c, b, h2) - fit(a, b, h) + log_prior(k + 1) - log_prior(k)
        ratio += log_normal(h1, LEVEL_SD) + log_normal(h2, LEVEL_SD) - log_normal(h, LEVEL_SD)
        ratio -= 0 if FORGET_CORRECTION else log_normal(u, SPLIT)
        if log_u[t] < ratio:
            cuts.insert(j, c)
            levels[j:j + 1] = [h1, h2]
            jumps += 1
    elif move == 1 and k > 0:                    # death: the exact reverse, merge two levels
        j = int(rng.integers(k))
        a, c, b, h1, h2 = edges[j], cuts[j], edges[j + 2], levels[j], levels[j + 1]
        h = ((c - a) * h1 + (b - c) * h2) / (b - a)
        ratio = fit(a, b, h) - fit(a, c, h1) - fit(c, b, h2) + log_prior(k - 1) - log_prior(k)
        ratio += log_normal(h, LEVEL_SD) - log_normal(h1, LEVEL_SD) - log_normal(h2, LEVEL_SD)
        ratio += 0 if FORGET_CORRECTION else log_normal(h2 - h1, SPLIT)
        if log_u[t] < ratio:
            del cuts[j]
            levels[j:j + 2] = [h]
            jumps += 1
    elif move == 2 and k > 0:                    # shift a change point between its neighbours
        j = int(rng.integers(k))
        a, old, b = edges[j], cuts[j], edges[j + 2]
        c = int(rng.integers(a + 1, b))
        new_fit = fit(a, c, levels[j]) + fit(c, b, levels[j + 1])
        if log_u[t] < new_fit - fit(a, old, levels[j]) - fit(old, b, levels[j + 1]):
            cuts[j] = c
    elif move == 3:                              # redraw one level from its exact conditional distribution
        j = int(rng.integers(k + 1))
        a, b = edges[j], edges[j + 1]
        precision = (b - a) / NOISE**2 + 1 / LEVEL_SD**2
        levels[j] = (total[b] - total[a]) / NOISE**2 / precision + rng.normal() / precision**0.5
    if t >= 2000:
        visits[len(cuts)] += 1
        if t % 20 == 0:
            average += np.repeat(levels, np.diff([0, *cuts, N]))
            where[cuts] += 1
            kept += 1
    if t % 40 == 0:
        trace.append(len(cuts))
share, exact = visits / visits.sum(), exact_posterior()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["where", "where"], ["trace", "k"]], figsize=(9, 8),
                             height_ratios=[2, 0.6, 1.5], layout="constrained")
time = np.arange(N) + 0.5
ax["data"].plot(time, y, "o", ms=4, label="data")
ax["data"].stairs(truth, color="k", ls="--", baseline=None, label="truth")
ax["data"].stairs(np.repeat(levels, np.diff([0, *cuts, N])), color="C1", lw=2, baseline=None,
                  label="last staircase")
ax["data"].plot(time, average / kept, "C6", lw=2, label="average over all models")
ax["data"].set(xlim=(0, N), ylabel="measurement")
ax["data"].legend(loc="lower right", ncols=2)
ax["where"].bar(range(N + 1), where / kept, 1, color="C2")
ax["where"].set(xlim=(0, N), xlabel="time", ylabel="share of\nsamples", title="where the changes were placed")
ax["trace"].plot(trace[-500:], "C1", lw=0.8, drawstyle="steps")
ax["trace"].set(title="number of changes, last 20,000 steps", xlabel="step / 40", ylabel="k",
                ylim=(-0.3, max(trace) + 1))
shown = np.arange(9)
ax["k"].bar(shown, share[:9], color="C1", alpha=0.75, label="share of steps spent at k")
ax["k"].plot(shown, exact[:9], "ko", label="exact p(k | data)")
ax["k"].set(title="how many changes?", xlabel="k", ylabel="probability")
ax["k"].legend()

print("k          " + "".join(f"{k:>8}" for k in range(8)))
print("chain      " + "".join(f"{p:>8.1%}" for p in share[:8]))
print("exact      " + "".join(f"{p:>8.1%}" for p in exact[:8]))
print(f"births and deaths accepted  {jumps / np.isin(moves, [0, 1]).sum():.1%}")
print(f"distance to the exact p(k)  {np.abs(share - exact).sum() / 2:.3f}")
plt.show()
