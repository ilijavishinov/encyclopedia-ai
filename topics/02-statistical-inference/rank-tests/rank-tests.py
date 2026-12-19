"""Rank tests: Mann-Whitney, Wilcoxon, Kruskal-Wallis and Friedman.

Replaces measurements by their ranks, gets the null distribution by counting, and
compares the power of the rank test with its classical rival (t-test or ANOVA).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, f as f_dist, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
TEST = "Mann-Whitney"  # "Mann-Whitney", "Wilcoxon", "Kruskal-Wallis" or "Friedman"
SHAPE = "normal"       # noise: "normal", "heavy tails", "skewed" or "uniform"
SHIFT = 1.0            # true shift from one group to the next
N = 14                 # per group, pairs or blocks
OUTLIER = 0            # push the largest value up by this much, e.g. 40
SEED = 0
STUDIES = 2000         # simulated studies per point of the power curves


def noise(size, rng):
    if SHAPE == "heavy tails":
        return rng.standard_t(2, size)
    if SHAPE == "skewed":
        return np.exp(rng.normal(size=size)) - 1
    return rng.uniform(-1.73, 1.73, size) if SHAPE == "uniform" else rng.normal(size=size)


def simulate(studies, shift, rng):
    """Data with shape (studies, groups, N). Pairs are stored as one group of differences."""
    if TEST == "Wilcoxon":
        return (shift + noise((studies, N), rng) - noise((studies, N), rng))[:, None]
    k = 2 if TEST == "Mann-Whitney" else 3
    x = noise((studies, k, N), rng) + shift * np.arange(k)[:, None]
    if TEST == "Friedman":     # every block has its own level, shared by the three treatments
        x += 2.5 * rng.normal(size=(studies, 1, N))
    return x


def ranks(x, axis):
    return x.argsort(axis).argsort(axis) + 1.0


def exact_null():
    """Probability of every value of U or W+ when the labels (or signs) are pure chance."""
    if TEST == "Wilcoxon":     # each rank 1..N is in the sum or not, like a fair coin
        ways = np.array([1.0])
        for rank in range(1, N + 1):
            ways = np.r_[ways, np.zeros(rank)] + np.r_[np.zeros(rank), ways]
        return ways / ways.sum()
    ways = np.zeros((N + 1, N * N + 1))   # ways[c, u]: choose c of the ranks seen so far with U = u
    ways[0, 0] = 1
    for rank in range(1, 2 * N + 1):
        for c in range(min(N, rank), 0, -1):
            beaten = rank - c             # how many A values this B value beats
            if beaten <= N * N:
                ways[c, beaten:] += ways[c - 1, :N * N + 1 - beaten]
    return ways[N] / ways[N].sum()


def rank_test(x):
    """Returns the statistic, the p-value and the ranks."""
    studies, k, n = x.shape
    if TEST in ("Mann-Whitney", "Wilcoxon"):
        if TEST == "Wilcoxon":            # rank the sizes, add up the ranks of the positive differences
            r = ranks(np.abs(x), 2)
            statistic = np.where(x > 0, r, 0).sum((1, 2))
        else:
            r = ranks(x.reshape(studies, -1), 1).reshape(x.shape)
            statistic = r[:, 1].sum(1) - n * (n + 1) / 2
        lower_tail = NULL.cumsum()
        extreme = np.minimum(statistic, len(NULL) - 1 - statistic).astype(int)
        return statistic, np.minimum(1, 2 * lower_tail[extreme]), r
    if TEST == "Friedman":                # rank only within each block
        r = ranks(x, 1)
        statistic = 12 * n / (k * (k + 1)) * ((r.mean(2) - (k + 1) / 2)**2).sum(1)
    else:
        total = k * n
        r = ranks(x.reshape(studies, -1), 1).reshape(x.shape)
        statistic = 12 / (total * (total + 1)) * n * ((r.mean(2) - (total + 1) / 2)**2).sum(1)
    return statistic, chi2.sf(statistic, k - 1), r


def classical_test(x):
    """p-value of the t-test or F-test for the same design."""
    studies, k, n = x.shape
    mean, var = x.mean(2), x.var(2, ddof=1)
    if TEST == "Wilcoxon":
        return 2 * t_dist.sf(np.abs(mean[:, 0]) / np.sqrt(var[:, 0] / n), n - 1)
    if TEST == "Mann-Whitney":            # Welch's t-test
        df = var.sum(1)**2 * (n - 1) / (var**2).sum(1)
        return 2 * t_dist.sf(np.abs(mean[:, 1] - mean[:, 0]) / np.sqrt(var.sum(1) / n), df)
    between = n * mean.var(1, ddof=1)
    df = k * (n - 1)
    within = var.mean(1)
    if TEST == "Friedman":                # remove the block levels first
        rest = x - x.mean(1, keepdims=True) - mean[:, :, None] + x.mean((1, 2), keepdims=True)
        df = (k - 1) * (n - 1)
        within = (rest**2).sum((1, 2)) / df
    return f_dist.sf(between / within, k - 1, df)


# --- compute ------------------------------------------------------------
NULL = exact_null() if TEST in ("Mann-Whitney", "Wilcoxon") else None
rng = np.random.default_rng(SEED)
x = simulate(1, SHIFT, rng)
x[np.unravel_index(x.argmax(), x.shape)] += OUTLIER
statistic, p, r = rank_test(x)
p_classical = classical_test(x)
shifts = np.linspace(0, 2, 9)
samples = [simulate(STUDIES, s, rng) for s in shifts]
power_rank = [(rank_test(s)[1] < 0.05).mean() for s in samples]
power_classical = [(classical_test(s) < 0.05).mean() for s in samples]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["null", "power"]], figsize=(9, 7), layout="constrained")
values, position = x[0].ravel(), r[0].ravel()
group = np.repeat(["C1", "C0", "C2"][:x.shape[1]], N)   # colour of every value
if TEST == "Friedman":
    block = np.tile(np.arange(N), 3)
    ax["map"].scatter(values, block, c=group)
    right = values.max() + 2 + position * 0.8
    ax["map"].scatter(right, block, c=group)
    ax["map"].set(title="left: raw values, one row per block; right: rank within the block", ylabel="block")
else:
    size = np.abs(values) if TEST == "Wilcoxon" else values
    color = np.where(values > 0, "C0", "C1") if TEST == "Wilcoxon" else group
    scaled = (size - size.min()) / np.ptp(size)
    even = (position - 1) / (len(position) - 1)
    for v, e, c in zip(scaled, even, color):
        ax["map"].plot([v, e], [1, 0], "o-", color=c, alpha=0.6, lw=1)
    ax["map"].set_yticks([0, 1], ["rank", "|difference|" if TEST == "Wilcoxon" else "value"])
    ax["map"].set(title=f"{TEST}: values (top) become evenly spaced ranks (bottom)", xticks=[])
    ax["map"].grid(False)

if NULL is not None:
    s = np.arange(len(NULL))
    extreme = abs(s - s.mean()) >= abs(statistic[0] - s.mean()) - 1e-9
    ax["null"].bar(s, NULL, 1.0, color=np.where(extreme, "C7", "C0"))
else:
    s = np.linspace(0.01, max(10, statistic[0] * 1.2), 300)
    ax["null"].plot(s, chi2.pdf(s, 2), "C0")
    ax["null"].fill_between(s, chi2.pdf(s, 2), where=s >= statistic[0], color="C7", alpha=0.5)
ax["null"].axvline(statistic[0], color="k")
ax["null"].set(title=f"null distribution (p = {p[0]:.4f})", xlabel="statistic if labels were random", yticks=[])
ax["power"].plot(shifts, power_rank, "C6o-", label="rank test")
ax["power"].plot(shifts, power_classical, "C3o-", label="t-test" if x.shape[1] < 3 else "ANOVA F-test")
ax["power"].axhline(0.05, color="0.6", ls="--", lw=1)
ax["power"].set(title=f"power, {SHAPE} noise", xlabel="true shift", ylim=(0, 1.03))
ax["power"].legend()

print(f"{TEST}, n = {N}, {SHAPE} noise")
print(f"statistic          {statistic[0]:.2f}")
print(f"rank test p        {p[0]:.4f}")
print(f"classical test p   {p_classical[0]:.4f}")
if TEST == "Mann-Whitney":
    print(f"P(B > A) estimate  {statistic[0] / N**2:.1%}")
print("power at shift 0, 0.5, 1: rank test " + ", ".join(f"{power_rank[i]:.1%}" for i in (0, 2, 4)))
print("                          classical " + ", ".join(f"{power_classical[i]:.1%}" for i in (0, 2, 4)))
plt.show()
