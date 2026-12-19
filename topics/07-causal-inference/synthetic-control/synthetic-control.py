"""Synthetic control.

Builds an untreated twin of one treated unit as a weighted average of donors,
reads the effect off the gap, and repeats the exercise for every donor (placebos).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EFFECT = -12.0    # full effect, reached after 5 periods
BEFORE = 22       # number of periods before the treatment
OUTSIDE = 0.0     # push the treated unit outside the donors' range
NOISE = 1.0
REMOVED = []      # donors to leave out, e.g. [4]
DONORS = 19
PERIODS = 36
SEED = 15


def simulate(rng):
    """Every series = own level + own reactions to two hidden common factors + noise."""
    shocks = rng.normal(size=(PERIODS, 2)) * [1.1, 1.6]
    trend = np.cumsum(shocks[:, 0] - 0.7)
    cycle = np.zeros(PERIODS)
    for t in range(PERIODS):
        cycle[t] = 0.85 * (cycle[t - 1] if t else 0) + shocks[t, 1]
    reactions = np.c_[rng.normal(100, 14, DONORS), rng.normal(1, 0.7, DONORS), rng.normal(0, 1.6, DONORS)]
    treated = np.array([0.45, 0.35, 0.2]) @ reactions[[3, 8, 14]]   # a true mix of three donors
    treated[0] += OUTSIDE
    series = np.c_[np.ones(PERIODS), trend, cycle] @ np.vstack([treated, reactions]).T
    series += rng.normal(0, NOISE, series.shape)
    series[:, 0] += true_effect
    return series.T                                                 # row 0 is the treated unit


def project_to_simplex(v):
    """Closest point with non-negative entries that sum to 1."""
    u = np.sort(v)[::-1]
    thresholds = (np.cumsum(u) - 1) / np.arange(1, len(v) + 1)
    return np.maximum(v - thresholds[u > thresholds][-1], 0)


def fit_weights(target, donors, steps=3000):
    """Least squares on the periods before treatment, under the two constraints (FISTA)."""
    A, b = donors[:, :BEFORE].T, target[:BEFORE]
    A, b = A - b[:, None], np.zeros(BEFORE)            # same misfit when the weights sum to 1
    step = 1 / np.linalg.norm(A, 2) ** 2
    w = z = np.full(len(donors), 1 / len(donors))
    momentum = 1.0
    for _ in range(steps):
        new = project_to_simplex(z - step * A.T @ (A @ z - b))
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        z = new + (momentum - 1) / next_momentum * (new - w)
        w, momentum = new, next_momentum
    return w


def rms(v):
    return np.sqrt(np.mean(v**2))


# --- compute ------------------------------------------------------------
time = np.arange(PERIODS)
true_effect = np.where(time >= BEFORE, EFFECT * np.clip((time - BEFORE + 1) / 5, 0, 1), 0)
Y = simulate(np.random.default_rng(SEED))
pool = [j for j in range(1, DONORS + 1) if j not in REMOVED]
weights = fit_weights(Y[0], Y[pool])
twin = weights @ Y[pool]
gap = Y[0] - twin

placebo_gaps = []
for j in pool:                                         # pretend donor j was treated
    others = [k for k in pool if k != j]
    placebo_gaps.append(Y[j] - fit_weights(Y[j], Y[others]) @ Y[others])
ratio = rms(gap[BEFORE:]) / rms(gap[:BEFORE])
placebo_ratios = np.array([rms(g[BEFORE:]) / rms(g[:BEFORE]) for g in placebo_gaps])
p_value = (1 + np.sum(placebo_ratios >= ratio)) / (len(pool) + 1)

change = Y[:, BEFORE:].mean(1) - Y[:, :BEFORE].mean(1)
did = change[0] - change[pool].mean()

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(9, 9), height_ratios=[2, 0.8, 1.4],
                                          layout="constrained")
for j, w in zip(pool, weights):
    top.plot(Y[j], lw=1, color="C0" if w > 0.02 else "0.6", alpha=0.35 + 0.6 * w if w > 0.02 else 0.4)
top.plot(Y[pool].mean(0), ":", color="C3", lw=2, label="plain average of donors")
top.plot(Y[0], color="C1", lw=3, label="treated unit")
top.plot(twin, "--", color="C0", lw=2.5, label="synthetic twin")
top.fill_between(time, twin, Y[0], where=time >= BEFORE - 1, color="C1", alpha=0.2)
top.set(title="thin lines: donors (blue = used)", ylabel="outcome")
top.legend(ncols=3)
middle.bar(pool, weights, color="C0")
middle.set(title="donor weights", xlabel="donor", ylabel="weight", xticks=range(1, DONORS + 1))
bottom.plot(np.transpose(placebo_gaps), color="0.6", lw=1, alpha=0.6)
bottom.plot([], color="0.6", label="placebos")
bottom.plot(gap, color="C1", lw=3, label="treated unit's gap")
bottom.plot(true_effect, "k:", label="true effect")
bottom.set(title="actual − synthetic", xlabel="period", ylabel="gap")
bottom.legend(ncols=3)
for a in (top, bottom):
    a.axvline(BEFORE - 0.5, color="k", ls="--", lw=1)

print(f"true average effect        {true_effect[BEFORE:].mean():.1f}")
print(f"synthetic control          {gap[BEFORE:].mean():.1f}")
print(f"difference-in-differences  {did:.1f}")
print(f"gap size before (RMSPE)    {rms(gap[:BEFORE]):.2f}")
print(f"gap size after / before    {ratio:.1f}")
print(f"placebo p-value            {p_value:.2f}")
print("weights                    " + ", ".join(f"{j}: {w:.2f}" for j, w in zip(pool, weights) if w > 0.02))
plt.show()
