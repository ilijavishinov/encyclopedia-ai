"""Delta method.

Pushes the sampling distribution of a mean through a function and compares the true
spread of the result with the one predicted by the function's tangent line.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
REPORT = "1/mean"  # 1/mean, log mean, mean squared, sqrt of mean count, ratio of means
MU = 1.0          # true mean of x (the page uses 2 for the square and the ratio, 3 for counts)
N = 5             # sample size (the page uses 10 for counts)
RHO = 0.0         # correlation between x and y, only for the ratio (mean of y is 2, both sds are 1)
SEED = 12

# name: (function, its derivative, second derivative, variance of one observation)
FUNCTIONS = {
    "1/mean": (lambda x: 1 / x, lambda x: -1 / x**2, lambda x: 2 / x**3, lambda m: m**2),
    "log mean": (np.log, lambda x: 1 / x, lambda x: -1 / x**2, lambda m: m**2),
    "mean squared": (np.square, lambda x: 2 * x, lambda x: 2.0, lambda m: 1.0),
    "sqrt of mean count": (np.sqrt, lambda x: 0.5 / np.sqrt(x), lambda x: -0.25 * x**-1.5, lambda m: m),
}


def sampling_distribution(n):
    """Exact distribution of the sample mean: possible values and their probabilities."""
    if REPORT == "sqrt of mean count":          # a sum of Poisson counts is Poisson
        k = np.arange(int(stats.poisson.ppf(1 - 1e-12, MU * n)) + 1)
        return k / n, stats.poisson.pmf(k, MU * n)
    # exponential waiting times: the mean is gamma distributed; normal data: it is normal
    dist = stats.norm(MU, 1 / np.sqrt(n)) if REPORT == "mean squared" else stats.gamma(n, scale=MU / n)
    edges = dist.ppf(np.linspace(1e-9, 1 - 1e-9, 40001))
    return (edges[1:] + edges[:-1]) / 2, np.diff(dist.cdf(edges))


def compare(n):
    """(true sd of the output, delta-method sd, true mean of the output)"""
    g, slope, _, var = FUNCTIONS[REPORT]
    x, p = sampling_distribution(n)
    mean = p @ g(x)
    return np.sqrt(p @ (g(x) - mean) ** 2), abs(slope(MU)) * np.sqrt(var(MU) / n), mean


def compare_ratio(n, rng, repeats=40000):
    """The same for mean(y)/mean(x): the variance formula uses the gradient and the covariance."""
    ratio = 2 / MU
    delta = np.sqrt((1 - 2 * ratio * RHO + ratio**2) / n) / MU
    means = rng.multivariate_normal([MU, 2], np.array([[1, RHO], [RHO, 1]]) / n, repeats)
    r = means[:, 1] / means[:, 0]
    width = np.subtract(*np.quantile(r, [0.975, 0.025]))   # a ratio has wild tails: use the central 95%
    return width / 3.92, delta, means


# --- compute and draw -----------------------------------------------------
rng = np.random.default_rng(SEED)
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[2.4, 1], layout="constrained")
sizes = np.unique(np.geomspace(3, 500, 16).astype(int))

if REPORT == "ratio of means":
    true_sd, delta_sd, means = compare_ratio(N, rng)
    share = [np.divide(*compare_ratio(n, rng)[1::-1]) for n in sizes]
    ratio, x = 2 / MU, np.array([0, means[:, 0].max()])
    top.plot(*means[:1500].T, ".", ms=4, alpha=0.4, label="repeated experiments")
    top.plot(x, ratio * x, "k", label="true ratio")
    for k in (-2, 2):
        top.plot(x, (ratio + k * delta_sd) * x, "--", color="C1",
                 label="± 2 delta-method SE" if k > 0 else None)
    top.set(xlabel="mean of x", ylabel="mean of y", title="each ray has a constant ratio",
            ylim=(0, means[:1500, 1].max()))
    print(f"SE ignoring the covariance {np.sqrt((1 + ratio**2) / N) / MU:.3f}")
else:
    g, slope, curvature, var = FUNCTIONS[REPORT]
    true_sd, delta_sd, true_mean = compare(N)
    share = [np.divide(*compare(n)[1::-1]) for n in sizes]
    draws, p = sampling_distribution(N)
    sd = np.sqrt(var(MU) / N)
    x = np.linspace(max(MU - 4 * sd, MU * 0.04) if REPORT != "mean squared" else MU - 4 * sd, MU + 4.5 * sd,
                    300)
    spread = max(true_sd, delta_sd)
    y0, y1 = g(MU) - 3.5 * spread, g(MU) + 4.5 * spread
    top.plot(x, g(x), "k", lw=2.2, label="the function g")
    top.plot(x, g(MU) + slope(MU) * (x - MU), "--", color="C1", lw=2, label="its tangent at the true mean")
    top.plot(MU, g(MU), "o", color="C7", ms=8)
    # input distribution along the bottom, output distribution along the left side
    step = 0.5 / N if REPORT == "sqrt of mean count" else None
    bins = np.r_[draws - step, draws[-1] + step] if step else np.linspace(*np.quantile(draws, [1e-4, 0.9999]),
                                                                          70)
    h, edges = np.histogram(draws, bins, weights=p, density=True)
    top.stairs(y0 + 0.2 * (y1 - y0) * h / h.max(), edges, baseline=y0, fill=True, color="C2", alpha=0.35,
               label="distribution of the mean")
    h, edges = np.histogram(g(draws), np.sort(g(np.maximum(bins, 0))) if step else np.linspace(y0, y1, 90),
                            weights=p,
                            density=True)
    left, room, y = x[0] - 0.3 * np.ptp(x), 0.26 * np.ptp(x), np.linspace(y0, y1, 400)
    bell = stats.norm.pdf(y, g(MU), delta_sd) if delta_sd > 0 else np.zeros_like(y)
    top.stairs(left + room * h / h.max(), edges, baseline=left, orientation="horizontal", fill=True,
               color="C0",
               alpha=0.4, label="true distribution of the result")
    top.plot(left + room * bell / h.max(), y, "--", color="C1")
    top.set(xlim=(left, x[-1]), ylim=(y0, y1), xlabel="sample mean", ylabel=REPORT)
    print(f"slope at the true mean  {slope(MU):.2f}")
    print(f"bias                    {true_mean - g(MU):.3f}")
    print(f"bias by ½·g''·σ²/n      {curvature(MU) * var(MU) / N / 2:.3f}")
top.legend(loc="upper right")
bottom.semilogx(sizes, share, color="C1")
bottom.plot(N, delta_sd / true_sd, "o", color="C1")
bottom.axhline(1, color="0.6", ls="--")
bottom.set(xlabel="sample size n", title="delta-method spread ÷ true spread",
           ylim=(0, max(1.3, 1.1 * max(share))))

print(f"delta-method SE         {delta_sd:.3f}")
print(f"true spread             {true_sd:.3f}")
print(f"predicted ÷ true        {delta_sd / true_sd:.0%}")
plt.show()
