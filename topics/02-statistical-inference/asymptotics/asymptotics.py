"""Asymptotics: consistency, rates of convergence and limiting distributions.

Follows seven estimators as the sample grows: do they reach the truth, how fast does the error
shrink, and what shape does it have once it is rescaled by the right power of n?
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
ESTIMATOR = "exponential mean"  # exponential mean, normal median, uniform maximum, normal variance,
#                                 cauchy median, cauchy mean, first observation
N = 3                           # sample size of the histogram
PATHS = 10                      # growing samples in the first panel
REPEATS = 4000
N_MAX = 10_000
SEED = 1

# name: (data, statistic, true value, r: the error shrinks like n^-r, limit of n^r * error)
CASES = {
    "exponential mean": (stats.expon(), "mean", 1, 0.5, stats.norm(0, 1)),
    "normal median": (stats.norm(), "median", 0, 0.5, stats.norm(0, np.sqrt(np.pi / 2))),
    "uniform maximum": (stats.uniform(), "max", 1, 1, stats.weibull_max(1)),   # exponential, mirrored
    "normal variance": (stats.norm(), "variance", 1, 0.5, stats.norm(0, np.sqrt(2))),
    "cauchy median": (stats.cauchy(), "median", 0, 0.5, stats.norm(0, np.pi / 2)),
    "cauchy mean": (stats.cauchy(), "mean", 0, 0, None),
    "first observation": (stats.norm(), "first", 0, 0, None),
}


def running(x, statistic, sizes):
    """The statistic of the first n values of x, for every n in sizes."""
    if statistic == "median":     # odd sizes, so that the median is one of the observations
        return np.array([np.median(x[: n - 1 + n % 2]) for n in sizes])
    k = np.arange(1, len(x) + 1)
    path = {"mean": np.cumsum(x) / k, "max": np.maximum.accumulate(x), "first": np.full(len(x), x[0]),
            "variance": np.cumsum(x**2) / k - (np.cumsum(x) / k) ** 2}[statistic]
    return path[sizes - 1]


def estimates(name, n, rng, repeats):
    """Estimates at sample size n, drawn directly from their exact sampling distribution."""
    data, statistic = CASES[name][:2]
    if statistic == "max":
        return rng.random(repeats) ** (1 / n)
    if statistic == "median":     # the middle order statistic of n uniforms is Beta(k, k)
        k = (n + 1) // 2
        return data.ppf(rng.beta(k, k, repeats))
    if name == "exponential mean":
        return rng.gamma(n, 1 / n, repeats)
    if name == "normal variance":
        return rng.gamma((n - 1) / 2, 2, repeats) / n if n > 1 else np.zeros(repeats)
    return data.rvs(repeats, random_state=rng)     # mean of Cauchy values = one Cauchy value


def exact_cdf(name, z, n):
    """P(n^r * error <= z) at this finite n."""
    k = (n + 1) // 2
    return {"exponential mean": lambda: stats.gamma(n).cdf(n + np.sqrt(n) * z),
            "normal median": lambda: stats.beta(k, k).cdf(stats.norm.cdf(z / np.sqrt(n))),
            "cauchy median": lambda: stats.beta(k, k).cdf(stats.cauchy.cdf(z / np.sqrt(n))),
            "normal variance": lambda: stats.chi2(n - 1).cdf(n + np.sqrt(n) * z),
            "uniform maximum": lambda: np.clip(1 + z / n, 0, 1) ** n}[name]()


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
data, statistic, truth, rate, limit = CASES[ESTIMATOR]
sizes = np.unique(np.round(np.logspace(0, 4, 61)).astype(int))
paths = [running(data.rvs(N_MAX, random_state=rng), statistic, sizes) for _ in range(PATHS)]
typical = {name: [np.median(np.abs(estimates(name, n, rng, 1500) - case[2])) for n in sizes[::3]]
           for name, case in CASES.items()}
now = estimates(ESTIMATOR, N, rng, REPEATS)

# --- draw ---------------------------------------------------------------
fig, (top, mid, low) = plt.subplots(3, 1, figsize=(8, 9.5), layout="constrained")
for i, path in enumerate(paths):
    top.plot(sizes, path, color="C0", lw=2.2 if i == 0 else 1, alpha=1 if i == 0 else 0.5)
top.axhline(truth, color="k", label="truth")
if rate == 0.5:
    band = 1.96 * limit.std() / np.sqrt(sizes)
    top.plot(sizes, truth + band, "--", color="0.6", label="truth ± 1.96 √(V/n)")
    top.plot(sizes, truth - band, "--", color="0.6")
top.axvline(N, color="C3")
top.set(xscale="log", title=f"{ESTIMATOR}: {PATHS} growing samples", xlabel="observations so far",
        ylabel="estimate",
        ylim={"exponential mean": (0, 2.5), "uniform maximum": (0.2, 1.1), "normal variance": (0, 2.5),
              "cauchy mean": (-6, 6)}.get(ESTIMATOR, (-2, 2)))
top.legend()

for i, (name, error) in enumerate(typical.items()):
    chosen = name == ESTIMATOR
    mid.loglog(sizes[::3], error, color=f"C{i}", lw=3.5 if chosen else 1.4, label=name)
mid.axvline(N, color="C3")
mid.set(title="typical error: the slope is the rate", xlabel="sample size n",
        ylabel="median |estimate − truth|")
mid.legend(fontsize=8, ncols=2, loc="lower left")

scaled = N**rate * (now - truth)
span = {"uniform maximum": (-7, 1), "cauchy mean": (-8, 8)}.get(
    ESTIMATOR, (-4 * limit.std(), 4 * limit.std()) if limit else (-4, 4))
bins = np.linspace(*span, 65)
low.hist(scaled, bins, weights=np.full(REPEATS, 1 / REPEATS / (bins[1] - bins[0])), color="C0", alpha=0.6,
         label=f"{REPEATS} rescaled errors at n = {N}")
gap = np.nan
if limit:
    z = np.linspace(*span, 800)
    low.plot(z, limit.pdf(z), "k", lw=2, label="limit distribution")
    wide = np.linspace(1.3 * span[0], 1.3 * span[1], 4000)
    gap = np.abs(exact_cdf(ESTIMATOR, wide, N) - limit.cdf(wide)).max()
low.set(title="zoom in at the right speed", xlabel={0.5: "√n", 1: "n",
                                                    0: "1"}[rate] + " · (estimate − truth)",
        ylabel="density")
low.legend()

slope = np.polyfit(np.log(sizes[18::3]), np.log(typical[ESTIMATOR][6:]), 1)[0]
print(f"typical error at n = {N}      {np.median(np.abs(now - truth)):.4f}")
average = "undefined" if ESTIMATOR == "cauchy mean" else f"{now.mean() - truth:.4f}"
print(f"average estimate - truth    {average}")
print(f"slope of the error line     {slope:.2f}")
print(f"largest gap to the limit    {gap:.3f}" if limit else "no limit: the error never shrinks")
print(f"consistent?                 {'yes' if rate else 'no'}")
plt.show()
