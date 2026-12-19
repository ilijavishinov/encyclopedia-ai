"""Hierarchical models: partial pooling of noisy group means.

Each group's own mean is pulled toward the overall mean, and the pull is strongest for the groups
with the least data. How strong it is in general is learned from all groups together.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GROUPS = 12             # 3 to 20
TRUE_TAU = 0.4          # how much the true group means really differ, 0 to 1.5
MAX_SIZE = 60           # largest possible group, 4 to 200
TAU_MODE = "estimated"  # estimated (empirical Bayes), manual
MANUAL_TAU = 0.3        # only for "manual", 0 to 2
SIGMA = 1.0             # noise of one observation
SEED = 54
REPEATS = 200           # new sets of groups per point of the right-hand plot


def make_groups(true_tau, rng):
    """True means, observed means and sizes of the groups (many small ones, few large ones)."""
    size = np.round(2 * (MAX_SIZE / 2) ** rng.uniform(size=GROUPS))
    theta = rng.normal(0, true_tau, GROUPS)
    y_bar = rng.normal(theta, SIGMA / np.sqrt(size))   # the mean of `size` observations
    order = y_bar.argsort()
    return theta[order], y_bar[order], size[order]


def estimate_tau2(y_bar, se2):
    """Variance of the true means by maximum likelihood.

    The observed means scatter by tau² + se². Whatever the noise se² does not explain is tau².
    """
    tau2 = max(0, y_bar.var() - se2.mean())
    for _ in range(50):
        w = 1 / (tau2 + se2)                   # precise groups count more
        mu = w @ y_bar / w.sum()
        tau2 = max(0, w**2 @ ((y_bar - mu) ** 2 - se2) / (w**2).sum())
    return tau2


def partial_pooling(y_bar, size):
    se2 = SIGMA**2 / size
    tau2 = MANUAL_TAU**2 if TAU_MODE == "manual" else estimate_tau2(y_bar, se2)
    w = 1 / (tau2 + se2)
    mu = w @ y_bar / w.sum()
    trust = tau2 / (tau2 + se2)                # lambda: weight of the group's own data
    return trust * y_bar + (1 - trust) * mu, mu, np.sqrt(tau2), trust


def errors(theta, y_bar, size):
    """Mean squared error of: every group alone, all groups lumped together, partial pooling."""
    pooled, mu, *_ = partial_pooling(y_bar, size)
    return [np.mean((guess - theta) ** 2) for guess in (y_bar, mu, pooled)]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
theta, y_bar, size = make_groups(TRUE_TAU, rng)
pooled, mu, tau, trust = partial_pooling(y_bar, size)

spreads = np.linspace(0, 1.5, 9)
average = [np.mean([errors(*make_groups(t, rng)) for _ in range(REPEATS)], axis=0) for t in spreads]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=[1.5, 1], layout="constrained")
row = np.arange(GROUPS)
left.axvline(mu, color="k", ls="--", lw=1.2, label="pooled mean")
reach = 2 * SIGMA / np.sqrt(size)
left.hlines(row, y_bar - reach, y_bar + reach, color="C0", alpha=0.4, lw=1)
left.scatter(y_bar, row, s=12 + 70 * size / MAX_SIZE, color="C0",
             label="group's own mean (line: ±2 standard errors)")
for j in row:
    left.annotate("", (pooled[j], j), (y_bar[j], j), arrowprops=dict(arrowstyle="->", color="C1", lw=1.8))
left.plot([], [], color="C1", label="arrow tip: partial pooling")
left.plot(theta, row, "x", color="C2", mew=2, label="true mean")
left.set_yticks(row, [f"n = {n:.0f}" for n in size])
left.set(title=f"{GROUPS} groups, sorted by their own mean", xlabel="group mean", ylim=(-0.7, GROUPS + 2.2))
left.legend(loc="upper left", ncols=2, frameon=True, framealpha=1, edgecolor="white")

names = ["no pooling", "complete pooling", "partial pooling"]
right.plot(spreads, average, label=names)
right.axvline(TRUE_TAU, color="0.6", ls=":", lw=1.2)
right.set(title=f"average error over {REPEATS} new sets of groups", xlabel="true spread τ of the group means",
          ylabel="mean squared error", ylim=(0, 3 * average[0][0]))
right.legend()

print(f"τ used                  {tau:.3f}   (true τ {TRUE_TAU:g})")
for name, mse in zip(names, errors(theta, y_bar, size)):
    print(f"MSE {name:<19} {mse:.4f}")
for j in (size.argmin(), size.argmax()):
    print(f"group with n = {size[j]:<3.0f}      own mean {y_bar[j]:+.2f} -> {pooled[j]:+.2f},"
          f" trust λ = {trust[j]:.2f}")
plt.show()
