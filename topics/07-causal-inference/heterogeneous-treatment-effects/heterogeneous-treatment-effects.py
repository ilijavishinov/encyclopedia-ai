"""Heterogeneous treatment effects: meta-learners & causal forests.

Estimates how the effect of a treatment changes with a trait x, using four
recipes built from the same ingredient: bagged regression trees.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EFFECT = "step"    # "step" (only x > 0.5 benefits), "line", "constant", "zero"
SHARE = 0.5        # share of people treated
N = 800
NOISE = 0.8
TREES = 30
DATASETS = 10      # repeat with fresh data to measure the average error
SEED = 1

EFFECTS = {
    "step": lambda x: 2.0 * (x > 0.5),
    "line": lambda x: 1 + 0.7 * x,
    "constant": lambda x: np.ones_like(x),
    "zero": lambda x: np.zeros_like(x),
}
tau = EFFECTS[EFFECT]
GRID = np.linspace(-2, 2, 81)


def simulate(rng):
    x = np.sort(rng.uniform(-2, 2, N))      # sorted, so a tree node is a range of rows
    t = rng.random(N) < SHARE
    baseline = 1.5 * np.sin(2.6 * x) + 0.5 * x
    return x, t, baseline + tau(x) * t + rng.normal(0, NOISE, N)


def grow(x, y, z, min_leaf, both_arms=False, depth=8):
    """Cut points of one tree. A leaf predicts sum(zy) / sum(z²): the mean when z = 1,
    and the treatment effect when y and z are the centred outcome and treatment."""
    A, B = np.r_[0, np.cumsum(z * y)], np.r_[0, np.cumsum(z * z)]
    treated = np.r_[0, np.cumsum(z > 0)]
    cuts = []

    def score(lo, hi):                      # how much of the outcome a leaf on rows lo..hi explains
        return (A[hi] - A[lo]) ** 2 / (B[hi] - B[lo] + 1e-12)

    def split(lo, hi, level):
        i = np.arange(lo + min_leaf, hi - min_leaf + 1)
        i = i[x[i - 1] < x[i]] if len(i) else i
        if both_arms and len(i):            # an effect needs treated and untreated people on both sides
            left, right = treated[i] - treated[lo], treated[hi] - treated[i]
            i = i[(np.minimum(left, right) >= 4) & (np.minimum(i - lo - left, hi - i - right) >= 4)]
        if level == depth or not len(i):
            return
        gain = score(lo, i) + score(i, hi)
        best = i[gain.argmax()]
        if gain.max() > score(lo, hi) + 1e-9:
            cuts.append((x[best - 1] + x[best]) / 2)
            split(lo, best, level + 1)
            split(best, hi, level + 1)

    split(0, len(x), 0)
    return np.sort(cuts)


def forest(rng, x, y, at, z=None, honest=False):
    """Average of many trees, evaluated at the points `at`."""
    z = np.ones_like(x) if z is None else z
    total, count = np.zeros(len(at)), np.zeros(len(at))
    for _ in range(TREES * (3 if honest else 1)):
        if honest:                          # one part of the data picks the splits, another fills the leaves
            u = rng.random(len(x))
            rows, fill = np.flatnonzero(u < 0.35), np.flatnonzero((u >= 0.35) & (u < 0.7))
        else:
            rows = fill = np.sort(rng.integers(0, len(x), len(x)))
        cuts = grow(x[rows], y[rows], z[rows], 20 if honest else 8, both_arms=honest)
        leaf, leaf_at = np.searchsorted(cuts, x[fill]), np.searchsorted(cuts, at)
        top = np.bincount(leaf, z[fill] * y[fill], len(cuts) + 1)
        bottom = np.bincount(leaf, z[fill] ** 2, len(cuts) + 1)
        ok = bottom[leaf_at] > 1e-9
        total[ok] += (top[leaf_at] / np.maximum(bottom[leaf_at], 1e-9))[ok]
        count += ok
    return total / np.maximum(count, 1)


def s_learner(rng, x, t, y):
    """One model of y on (x, t): each node may split on x or on t; then flip t."""
    effect = np.zeros(len(GRID))

    def node(rows, level, lo, hi, arm):     # arm: None = both, else +1 treated, -1 untreated
        m, total = len(rows), y[rows].sum()
        best, where = total**2 / m + 1e-9, None
        if level < 8 and m >= 16:
            i = np.arange(8, m - 7)
            left = np.cumsum(y[rows])[i - 1]
            gain = np.where(x[rows[i - 1]] < x[rows[i]], left**2 / i + (total - left) ** 2 / (m - i), 0)
            if gain.max() > best:
                best, where = gain.max(), i[gain.argmax()]
            a, b = rows[t[rows]], rows[~t[rows]]
            if min(len(a), len(b)) >= 8 and y[a].sum() ** 2 / len(a) + y[b].sum() ** 2 / len(b) > best:
                node(a, level + 1, lo, hi, 1)
                node(b, level + 1, lo, hi, -1)
                return
        if where is None:                   # a leaf counts only if it treats the two arms differently
            if arm:
                effect[(GRID > lo) & (GRID <= hi)] += arm * total / m
            return
        cut = (x[rows[where - 1]] + x[rows[where]]) / 2
        node(rows[:where], level + 1, lo, cut, arm)
        node(rows[where:], level + 1, cut, hi, arm)

    for _ in range(TREES):
        node(np.sort(rng.integers(0, N, N)), 0, -np.inf, np.inf, None)
    return effect / TREES


def estimate(rng, x, t, y):
    x1, y1, x0, y0, e = x[t], y[t], x[~t], y[~t], t.mean()
    mu1, mu0 = forest(rng, x1, y1, GRID), forest(rng, x0, y0, GRID)

    # X-learner: guess everybody's missing outcome with the other group's model, then model the differences
    tau1 = forest(rng, x1, y1 - forest(rng, x0, y0, x1), GRID)
    tau0 = forest(rng, x0, forest(rng, x1, y1, x0) - y0, GRID)

    # causal forest: remove what x explains (out-of-fold), then grow trees on the effect itself
    fold, m = rng.random(N) < 0.5, np.zeros(N)
    for f in (fold, ~fold):
        m[f] = forest(rng, x[~f], y[~f], x[f])
    return {
        "S-learner": s_learner(rng, x, t, y),
        "T-learner": mu1 - mu0,
        "X-learner": e * tau0 + (1 - e) * tau1,
        "causal forest": forest(rng, x, y - m, GRID, z=t - e, honest=True),
    }, mu1, mu0


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
runs, first = [], None
for _ in range(DATASETS):
    data = simulate(rng)
    result = estimate(rng, *data)
    first = first or (data, result)
    runs.append([np.sqrt(np.mean((fit - tau(GRID)) ** 2)) for fit in result[0].values()])
(x, t, y), (fits, mu1, mu0) = first
errors = np.mean(runs, axis=0)

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 9), height_ratios=[1.3, 1.3, 0.7],
                                          layout="constrained")
for group, mu, color, name in [(~t, mu0, "C0", "untreated"), (t, mu1, "C1", "treated")]:
    top.scatter(x[group], y[group], s=9, alpha=0.4, lw=0, color=color)
    top.plot(GRID, mu, color=color, lw=2.5, label=f"{name}: data and forest")
top.set(title=f"one dataset, {t.sum()} of {N} treated", ylabel="outcome")
top.legend()
colors = ["C3", "C7", "C2", "C6"]
for (name, fit), color in zip(fits.items(), colors):
    middle.plot(GRID, fit, color=color, label=name)
middle.plot(GRID, tau(GRID), "k--", lw=2, label="true effect")
middle.set(xlabel="trait x", ylabel="effect τ(x)")
middle.legend(ncols=2)
bottom.barh(list(fits), errors, color=colors, alpha=0.75)
for name, values in zip(fits, np.transpose(runs)):
    bottom.plot(values, [name] * DATASETS, "k.", ms=4)
bottom.invert_yaxis()
bottom.set(title=f"error over {DATASETS} datasets", xlabel="RMSE of the estimated effect curve")

print(f"true effect: {EFFECT}, average {tau(GRID).mean():.2f}; {SHARE:.0%} treated, n = {N}")
for name, error in zip(fits, errors):
    print(f"{name:<15} average error {error:.2f}")
plt.show()
