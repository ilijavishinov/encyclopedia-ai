"""pass@k and pass^k: capability versus reliability.

Draws problems of different difficulty, samples n answers for each, and compares the
unbiased estimators of pass@k and pass^k with the naive plug-in estimate and the truth.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MEAN_SUCCESS = 0.3    # average per-sample success rate = pass@1 (0.02 to 0.9)
KAPPA = 0.4           # difficulty spread: 0.1 = all-or-nothing problems, 100 = all equally hard
N = 20                # samples generated per problem (1 to 100)
K = 10                # attempts (1 to 100)
PROBLEMS = 200
REPEATS = 400         # how often the N samples are redrawn to measure the bias
SEED = 4

rng = np.random.default_rng(SEED)


def chance_avoiding(n, k):
    """Entry m: chance that a random k-subset of n samples contains none of m marked ones.

    This is C(n-m, k) / C(n, k), computed stably as the product of (1 - k/j) for j = n-m+1 ... n.
    """
    if k > n:
        return np.full(n + 1, np.nan)     # n samples say nothing about more than n attempts
    return np.cumprod(np.r_[1, 1 - k / np.arange(n, 0, -1)])


def pass_at_k(c, n, k):
    """Unbiased: at least one of k samples passes = the subset does not avoid the c successes."""
    return (1 - chance_avoiding(n, k)[c]).mean(-1)


def pass_hat_k(c, n, k):
    """Unbiased: all k samples pass = the subset avoids the n - c failures."""
    return chance_avoiding(n, k)[n - c].mean(-1)


def plug_in(c, n, k):
    """Naive: treat the observed rate c/n as the true p. Too low on average (Jensen)."""
    return (1 - (1 - c / n) ** k).mean(-1)


# --- compute ------------------------------------------------------------
p = rng.beta(MEAN_SUCCESS * KAPPA, (1 - MEAN_SUCCESS) * KAPPA, PROBLEMS)   # true success rates
c = rng.binomial(N, p)                                                     # passing samples
ks = np.arange(1, 101)
true_at = np.array([(1 - (1 - p) ** k).mean() for k in ks])
true_all = np.array([(p**k).mean() for k in ks])
est_at = np.array([pass_at_k(c, N, k) for k in ks])
est_all = np.array([pass_hat_k(c, N, k) for k in ks])
est_plug = np.array([plug_in(c, N, k) for k in ks])

c_again = rng.binomial(N, p, (REPEATS, PROBLEMS))      # the same problems, new samples
again_at, again_plug = pass_at_k(c_again, N, K), plug_in(c_again, N, K)
truth = true_at[K - 1]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["curves", "curves"], ["problems", "repeats"]],
                             figsize=(9, 7), height_ratios=[1.5, 1], layout="constrained")
a = ax["curves"]
shown = (ks <= N) & ((ks <= 10) | (ks % 5 == 0))
a.plot(ks, true_at, "C0", lw=2.4, label="pass@k (true)")
a.plot(ks[shown], est_at[shown], "C0o", ms=5, label=f"unbiased estimate from n = {N} samples")
a.plot(ks, est_plug, "C0--", lw=1.3, label="plug-in 1 − (1 − c/n)^k")
a.plot(ks, true_all, "C1", lw=2.4, label="pass^k (true)")
a.plot(ks[shown], est_all[shown], "C1o", ms=5, label="pass^k estimate")
a.axhline((p > 0.005).mean(), color="0.5", lw=1, ls=":", label="share of problems with p > 0.5%")
a.axvline(K, color="k", lw=1, ls="--")
a.set_xscale("log")
a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
a.minorticks_off()
a.set(xlabel="k (attempts per problem)", ylabel="fraction of problems", ylim=(0, 1.02))
fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncols=3)

ax["problems"].hist(p, bins=20, range=(0, 1), color="C6", alpha=0.75, edgecolor="white")
ax["problems"].set(title=f"difficulty of the {PROBLEMS} problems",
                   xlabel="per-sample success probability p", ylabel="problems")

b = ax["repeats"]
finite = np.r_[again_at[np.isfinite(again_at)], again_plug, truth]
bins = np.linspace(finite.min() - 0.01, finite.max() + 0.01, 31)
b.hist(again_plug, bins, color="C3", alpha=0.55, label="plug-in")
if K <= N:
    b.hist(again_at, bins, color="C0", alpha=0.5, label="unbiased")
b.axvline(truth, ymax=0.8, color="k", lw=1.5, ls="--", label="truth")
b.margins(y=0.3)
b.set(title=f"estimated pass@{K} over {REPEATS} repeats", xlabel=f"estimated pass@{K}", ylabel="repeats")
b.legend(loc="upper center", ncols=3)


def pct(value):
    return f"{value:.1%}" if np.isfinite(value) else "undefined (k > n)"


print(f"pass@1 (true)        {true_at[0]:.1%}")
print(f"pass@{K:<3} true        {truth:.1%}   unbiased {pct(est_at[K - 1])}   plug-in {est_plug[K - 1]:.1%}")
print(f"pass^{K:<3} true        {true_all[K - 1]:.1%}   estimate {pct(est_all[K - 1])}")
print(f"pass@100 (true)      {true_at[-1]:.1%}")
print(f"never solved in n    {(c == 0).mean():.0%} of problems")
if K <= N:
    print(f"error of unbiased    {100 * (again_at.mean() - truth):+.2f} points on average over the repeats")
print(f"error of plug-in     {100 * (again_plug.mean() - truth):+.2f} points on average over the repeats")
plt.show()
