"""Sufficient statistics.

Builds a second dataset that shares one summary with the first. If the summary is
sufficient, both give the same likelihood curve. Then shows the Rao-Blackwell improvement.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
MODEL = "normal mean"  # normal mean, normal sd, exponential, uniform, laplace
KEEP = "mean"     # summary both datasets share: mean, median, max, mean and variance, sorted values
N = 8             # sample size
SEED = 3
REPEATS = 4000    # datasets for the Rao-Blackwell comparison

POSITIVE = MODEL in ("exponential", "uniform")
TRUTH = {"normal mean": 1, "normal sd": 1.5, "exponential": 2, "uniform": 4, "laplace": 1}[MODEL]
THETA = np.linspace(*{"normal mean": (-1.5, 3.5), "normal sd": (0.4, 5), "exponential": (0.3, 7),
                      "uniform": (2, 7), "laplace": (-1.5, 3.5)}[MODEL], 600)


def draw(rng, size):
    return {"normal mean": lambda: rng.normal(1, 1, size), "normal sd": lambda: rng.normal(0, 1.5, size),
            "exponential": lambda: rng.exponential(2, size), "uniform": lambda: rng.uniform(0, 4, size),
            "laplace": lambda: rng.laplace(1, 1, size)}[MODEL]()


def relative_likelihood(x):
    """Likelihood of every candidate theta, scaled so the best one is 1."""
    t, v = THETA[:, None], x[None, :]
    logf = {"normal mean": lambda: -0.5 * (v - t) ** 2,
            "normal sd": lambda: -np.log(t) - 0.5 * (v / t) ** 2,
            "exponential": lambda: -np.log(t) - v / t,
            "uniform": lambda: np.where(v <= t, -np.log(t), -np.inf),
            "laplace": lambda: -np.abs(v - t)}[MODEL]().sum(1)
    return np.exp(logf - logf.max())


def twin(x, rng):
    """A new random dataset, shifted or rescaled until the chosen summary equals that of x."""
    if KEEP == "sorted values":
        return rng.permutation(x)
    summary = {"mean": np.mean, "median": np.median, "max": np.max, "mean and variance": np.mean}[KEEP]
    for _ in range(4000):
        y = draw(rng, len(x))
        if KEEP == "mean and variance":
            y = x.mean() + (y - y.mean()) * x.std() / y.std()
        else:
            y = y * summary(x) / summary(y) if POSITIVE else y + summary(x) - summary(y)
        if not POSITIVE or y.min() > 0:
            return y
    return y


def estimators(x):
    """A simple estimator, and the same one averaged over all datasets with equal sufficient statistic."""
    n = x.shape[1]
    if MODEL == "normal mean":
        return np.median(x, 1), x.mean(1), "sample median", "sample mean"
    if MODEL == "normal sd":       # Eddington's estimator against Fisher's
        constant = np.exp(gammaln(n / 2) - gammaln((n + 1) / 2)) / np.sqrt(2)
        eddington, fisher = np.sqrt(np.pi / 2) * abs(x).mean(1), constant * np.sqrt((x**2).sum(1))
        return eddington, fisher, "from mean |x|", "from mean x²"
    if MODEL == "exponential":
        return n * x.min(1), x.mean(1), "n × minimum", "sample mean"
    if MODEL == "uniform":
        return 2 * x.mean(1), (n + 1) / n * x.max(1), "2 × mean", "(n+1)/n × maximum"
    return x.mean(1), x.mean(1), "sample mean", "sample mean (nothing to gain)"


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
data = draw(rng, N)
other = twin(data, rng)
curve, other_curve = relative_likelihood(data), relative_likelihood(other)
gap = abs(curve - other_curve).max()
crude, better, crude_name, better_name = estimators(draw(rng, (REPEATS, N)))

# --- draw ---------------------------------------------------------------
fig, (top, mid, bottom) = plt.subplots(3, 1, figsize=(8, 8.5), height_ratios=[0.6, 1.2, 1],
                                       layout="constrained")
top.plot(data, np.ones(N), "o", ms=9, alpha=0.85, label="your data")
top.plot(other, np.zeros(N), "o", ms=9, alpha=0.85, label=f"another dataset with the same {KEEP}")
top.set(ylim=(-0.6, 2.6), yticks=[], xlabel="x")
top.legend(loc="upper center", ncols=2)
mid.fill_between(THETA, curve, other_curve, color="C7", alpha=0.3, label="disagreement = information lost")
mid.plot(THETA, curve, lw=5, alpha=0.7, label="likelihood from your data")
mid.plot(THETA, other_curve, lw=2, label="likelihood from the other dataset")
mid.set(xlabel="candidate value of the parameter", ylabel="relative likelihood")
mid.legend(loc="upper right")
bins = np.linspace(*np.quantile(np.r_[crude, better], [0.003, 0.99]), 40)
bottom.hist(crude, bins, color="C3", alpha=0.5, label=crude_name)
bottom.hist(better, bins, color="C2", alpha=0.5, label="Rao-Blackwell: " + better_name)
bottom.axvline(TRUTH, color="k", ls="--")
bottom.set(xlabel="estimate", ylabel=f"count / {REPEATS}")
bottom.legend()

print(f"{MODEL}, keeping: {KEEP}")
print(f"largest gap between the curves  {gap:.3f}")
print(f"is the summary sufficient?      {'yes' if gap < 1e-6 else 'no'}")
print(f"variance of '{crude_name}'  {crude.var():.3f}")
print(f"after Rao-Blackwell         {better.var():.3f}  ({better.var() / crude.var():.0%})")
plt.show()
