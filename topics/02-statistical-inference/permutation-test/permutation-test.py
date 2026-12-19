"""Permutation test: could shuffled labels produce the same difference?

Shuffles the group labels thousands of times and counts how often chance alone
gives a difference in means as large as the observed one.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as t_distribution

# --- knobs (same as on the page) ---------------------------------------
TRUE_DIFFERENCE = 0.8    # true mean of B minus true mean of A
N = 10                   # observations per group
POPULATION = "normal"    # normal, skewed (lognormal)
SHUFFLES = 4000
SEED = 4

rng = np.random.default_rng(SEED)


def draw_group():
    """Both populations have mean 0."""
    z = rng.normal(size=N)
    return z if POPULATION == "normal" else np.exp(0.9 * z) - np.exp(0.9**2 / 2)


def permutation_test(a, b):
    """Returns the shuffled differences, the p-value and the last shuffled data set."""
    pooled = np.tile(np.r_[a, b], (SHUFFLES, 1))
    shuffled = rng.permuted(pooled, axis=1)      # every row is one random relabelling
    differences = shuffled[:, len(a):].mean(axis=1) - shuffled[:, :len(a)].mean(axis=1)
    observed = b.mean() - a.mean()
    as_extreme = np.sum(abs(differences) >= abs(observed) - 1e-12)
    return differences, (1 + as_extreme) / (1 + SHUFFLES), shuffled[-1]


def t_test(a, b):
    """Classical two-sample t-test with a pooled variance, for comparison."""
    pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    t = (b.mean() - a.mean()) / (pooled_sd * np.sqrt(2 / N))
    return 2 * t_distribution.sf(abs(t), 2 * N - 2)


# --- compute ------------------------------------------------------------
a = draw_group()
b = draw_group() + TRUE_DIFFERENCE
observed = b.mean() - a.mean()
differences, p_value, last = permutation_test(a, b)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[1, 1.6], layout="constrained")
jitter = np.arange(N) * 0.37 % 0.5 - 0.25        # vertical spread, only for readability
for values, row, color in [(a, 3, "C0"), (b, 2, "C1"), (last[:N], 1, "0.6"), (last[N:], 0, "0.6")]:
    top.plot(values, row + jitter, "o", ms=5, color=color)
    top.vlines(values.mean(), row - 0.4, row + 0.4, color=color, lw=3)
top.set_yticks([3, 2, 1, 0], ["A", "B", "shuffled A", "shuffled B"])
top.set(title="the real groups and one random relabelling (bars = means)", xlabel="value")

reach = max(1.5, 1.3 * abs(observed), abs(differences).max())
counts, edges = np.histogram(differences, np.linspace(-reach, reach, 51))
centers = (edges[1:] + edges[:-1]) / 2
extreme = abs(centers) >= abs(observed)
for mask, color, label in [(~extreme, "C2", "shuffled differences"),
                           (extreme, "C7", "as extreme as observed")]:
    bottom.bar(centers[mask], counts[mask], edges[1] - edges[0], color=color, label=label)
bottom.vlines(observed, 0, 1.1 * counts.max(), color="k", lw=2.2, label=f"observed difference {observed:.2f}")
bottom.vlines(-observed, 0, 1.1 * counts.max(), color="k", lw=1, ls="--", label="its mirror image")
bottom.set(title=f"{SHUFFLES} shuffles: p = {p_value:.4f}", ylabel="number of shuffles",
           xlabel="difference in means (B − A) after shuffling", ylim=(0, 1.35 * counts.max()))
bottom.legend(ncols=2, loc="upper left")

print(f"observed difference   {observed:.3f}")
error = np.sqrt(p_value * (1 - p_value) / SHUFFLES)
print(f"permutation p-value   {p_value:.4f}   (Monte Carlo error about {error:.4f})")
print(f"t-test p-value        {t_test(a, b):.3g}")
plt.show()
