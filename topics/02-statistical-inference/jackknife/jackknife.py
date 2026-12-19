"""Jackknife: bias and standard error from leaving one observation out at a time.

Recomputes a statistic n times with one observation missing, turns the changes into a bias
correction and a standard error, and checks both against thousands of fresh datasets.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STATISTIC = "variance"    # variance (divided by n), mean, squared mean, correlation, median (fails)
POPULATION = "normal"     # normal (mean 1, variance 1), exponential (mean 1); ignored by "correlation"
N = 10                    # sample size
DATASETS = 2000           # fresh datasets used to check the jackknife
TRUE_CORRELATION = 0.7
SEED = 4


# --- the method ---------------------------------------------------------
def statistic(x):
    """The statistic along the last axis of x (for the correlation: x[0] and x[1] are the two variables)."""
    if STATISTIC == "correlation":
        a, b = x - x.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt((a**2).sum(-1) * (b**2).sum(-1))
    return {"variance": np.var, "mean": np.mean, "median": np.median,
            "squared mean": lambda v, axis: v.mean(axis) ** 2}[STATISTIC](x, axis=-1)


def leave_one_out(x):
    """All n estimates with one observation missing; works on many datasets at once."""
    n = x.shape[-1]
    others = np.array([[j for j in range(n) if j != i] for i in range(n)])   # row i skips observation i
    return statistic(x[..., others])


def jackknife(x):
    n = x.shape[-1]
    estimate, loo = statistic(x), leave_one_out(x)
    average = loo.mean(-1)
    bias = (n - 1) * (average - estimate)
    se = np.sqrt((n - 1) / n * ((loo - average[..., None]) ** 2).sum(-1))
    return estimate, loo, estimate - bias, se


def draw_data(rng, shape):
    if STATISTIC == "correlation":
        a, b = rng.normal(size=(2, *shape))
        return np.stack([a, TRUE_CORRELATION * a + np.sqrt(1 - TRUE_CORRELATION**2) * b])
    return rng.normal(1, 1, shape) if POPULATION == "normal" else rng.exponential(1, shape)


# --- one dataset, then many ----------------------------------------------
rng = np.random.default_rng(SEED)
data = draw_data(rng, (N,))
estimate, loo, corrected, se = jackknife(data)

truth = {"variance": 1.0, "mean": 1.0, "squared mean": 1.0, "correlation": TRUE_CORRELATION,
         "median": 1.0 if POPULATION == "normal" else np.log(2)}[STATISTIC]
estimates, _, all_corrected, all_se = jackknife(draw_data(rng, (DATASETS, N)))
true_se = estimates.std()
coverage = np.mean(np.abs(all_corrected - truth) < 1.96 * all_se)

# --- draw ---------------------------------------------------------------
fig, (top, mid, low) = plt.subplots(3, 1, figsize=(8, 9), height_ratios=[1.3, 1, 0.9], layout="constrained")
colors = np.where(loo > estimate, "C0", "C7")
if STATISTIC == "correlation":
    length = 2.4 * (loo - estimate) / np.abs(loo - estimate).max()
    top.vlines(data[0], data[1], data[1] + length, color=colors, lw=2)
    top.plot(*data, "o", color="0.6")
    top.set(title="stems: how r changes without this point (blue up, red down)", xlabel="x", ylabel="y")
else:
    top.axhline(estimate, color="k", label=f"{STATISTIC} of all {N} points")
    top.axhline(loo.mean(), color="C1", ls="--", label="average of the leave-one-out values")
    top.vlines(data, estimate, loo, color=colors, lw=2)
    top.scatter(data, loo, color=colors, s=45, zorder=3)
    top.set(title="the estimate without each observation", xlabel="observation x",
            ylabel="estimate without it")
    top.legend()

# a line through (1/n, estimate) and (1/(n-1), leave-one-out average) hits 1/size = 0 at the corrected value
size = np.array([0, 1 / N, 1 / (N - 1)])
mid.plot(size, [corrected, estimate, loo.mean()], ":", color="C1")
mid.axhline(truth, color="C2", ls="--", label="true value")
mid.plot(size[2], loo.mean(), "o", color="C1", ms=8, label=f"average of samples of size {N - 1}")
mid.plot(size[1], estimate, "o", color="k", ms=8, label=f"estimate from all {N}")
mid.plot(0, corrected, "o", color="C0", ms=9, label="jackknife: extrapolated to infinite n")
mid.set(title="bias correction is an extrapolation", xlabel="1 / sample size", ylabel=STATISTIC)
mid.legend()

low.hist(np.minimum(all_se / true_se, 3.49), np.linspace(0, 3.5, 51), color="C0")
low.axvline(1, color="C2", lw=2)
low.set(title=f"jackknife SE ÷ true SE in {DATASETS} fresh datasets (green: perfect)", xlabel="ratio",
        ylabel="datasets")

print(f"estimate ({STATISTIC})   {estimate:.3f}")
print(f"jackknife corrected   {corrected:.3f}   (true value {truth:.3f})")
print(f"jackknife SE          {se:.3f}   (true SE {true_se:.3f})")
before, after = estimates.mean() - truth, all_corrected.mean() - truth
print(f"average bias          {before:.3f} before, {after:.3f} after")
print(f"distinct leave-one-out values: {len(np.unique(loo.round(9)))}")
low5, half, high5 = np.quantile(all_se / true_se, [0.05, 0.5, 0.95])
print(f"SE ratio, 5% / 50% / 95%: {low5:.2f} / {half:.2f} / {high5:.2f}")
print(f"±1.96 SE covers the truth {coverage:.0%}")
plt.show()
