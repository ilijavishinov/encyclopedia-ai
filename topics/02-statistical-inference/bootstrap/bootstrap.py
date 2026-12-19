"""Bootstrap: how uncertain is a statistic, judged from a single sample?

Redraws the sample from itself with replacement thousands of times and compares
the spread of the statistic with what fresh samples from the population would give.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STATISTIC = "median"   # mean, median, standard deviation, 90th percentile
N = 30                 # sample size
RESAMPLES = 5000
SEED = 4

STATISTICS = {         # each one works on the rows of a table, one dataset per row
    "mean": lambda rows: rows.mean(axis=1),
    "median": lambda rows: np.median(rows, axis=1),
    "standard deviation": lambda rows: rows.std(axis=1, ddof=1),
    "90th percentile": lambda rows: np.quantile(rows, 0.9, axis=1),
}
statistic = STATISTICS[STATISTIC]
rng = np.random.default_rng(SEED)


def population(shape):
    """Skewed (log-normal) population."""
    return np.exp(rng.normal(0.5, 0.6, shape))


# --- compute ------------------------------------------------------------
sample = np.sort(population(N))
estimate = statistic(sample[None])[0]

picks = rng.integers(0, N, (RESAMPLES, N))     # row b: which points resample b contains
boot = statistic(sample[picks])
boot_se = boot.std(ddof=1)
low, high = np.quantile(boot, [0.025, 0.975])  # percentile interval

truth = statistic(population((3000, N)))       # what only a simulation can do: 3000 fresh samples
left_out = np.mean([N - len(np.unique(row)) for row in picks]) / N

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[1, 2.4], layout="constrained")
times = np.bincount(picks[-1], minlength=N)    # how often the last resample picked each point
spread = 0.35 * np.sin(np.arange(N) * 2.399)   # vertical jitter, only for readability
top.scatter(sample, spread, s=45, facecolor="none", edgecolor="0.5", label="original sample")
top.scatter(sample[times > 0], spread[times > 0], s=45 * times[times > 0] ** 1.5, alpha=0.7,
            label="one resample: size = times picked")
top.axvline(estimate, color="C1", lw=2)
top.set(title=f"one resample leaves out {np.sum(times == 0)} of the {N} points", xlabel="x", yticks=[],
        ylim=(-0.6, 1.1), xlim=(0, None))
top.legend(ncols=2, loc="upper right")

first, last = np.quantile(np.r_[boot, truth], [0.002, 0.998])
edges = np.linspace(first - 0.1 * (last - first), last + 0.1 * (last - first), 41)
bottom.axvspan(low, high, color="C2", alpha=0.15, label="95% percentile interval")
bottom.hist(boot, edges, density=True, alpha=0.85, label=f"{RESAMPLES} bootstrap resamples")
density, _ = np.histogram(truth, edges, density=True)
bottom.plot((edges[1:] + edges[:-1]) / 2, density, "k--", label="true sampling distribution")
bottom.axvline(estimate, color="C1", lw=2, label="estimate from the original sample")
bottom.set(title=f"distribution of the {STATISTIC}", xlabel=STATISTIC, ylabel="density")
bottom.legend()

print(f"{STATISTIC} of the sample: {estimate:.3f}")
print(f"standard error      bootstrap {boot_se:.3f}, true {truth.std(ddof=1):.3f}")
print(f"95% interval        [{low:.2f}, {high:.2f}]")
print(f"points left out     {left_out:.1%} per resample, theory (1 - 1/n)^n = {(1 - 1 / N) ** N:.1%}")
plt.show()
