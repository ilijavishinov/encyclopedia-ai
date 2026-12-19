"""Credible intervals & posterior predictive checks.

Fits a count model to daily ticket numbers, cuts a 95% interval out of the
posterior, then asks whether fake datasets from the model look like the real one.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, logsumexp

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "overdispersed"   # poisson, overdispersed, extra zeros, trend
MODEL = "poisson"         # poisson, negative binomial
STATISTIC = "variance / mean"   # any key of STATISTICS
N = 60                    # days observed
LEVEL = 0.95
INTERVAL = "equal-tailed"       # equal-tailed, highest density
SEED = 8
TRUE_MEAN = 2.0           # the same in all four worlds
FAKES = 1000


def neighbour_correlation(y):
    d = y - y.mean(-1, keepdims=True)
    return (d[..., 1:] * d[..., :-1]).sum(-1) / np.maximum((d**2).sum(-1), 1e-12)


STATISTICS = {
    "variance / mean": lambda y: y.var(-1, ddof=1) / np.maximum(y.mean(-1), 1e-12),
    "share of zeros": lambda y: (y == 0).mean(-1),
    "maximum": lambda y: y.max(-1),
    "mean": lambda y: y.mean(-1),
    "neighbour correlation": neighbour_correlation,
}


def observe(rng, n):
    if TRUTH == "poisson":
        return rng.poisson(TRUE_MEAN, n)
    if TRUTH == "overdispersed":          # every day has its own rate
        return rng.poisson(rng.gamma(1.2, TRUE_MEAN / 1.2, n))
    if TRUTH == "extra zeros":            # closed on 35% of the days
        return rng.poisson(TRUE_MEAN / 0.65, n) * (rng.random(n) > 0.35)
    return rng.poisson(TRUE_MEAN * (0.15 + 1.7 * (np.arange(n) + 0.5) / n))


def posterior(y):
    """Posterior on a grid of (mean, size). The Poisson model is the limit of an infinite size."""
    n, s = len(y), y.sum()
    centre = max(y.mean(), 0.5 / n)
    spread = np.sqrt((centre if MODEL == "poisson" else 1.3 * max(centre, y.var(ddof=1))) / n) + 1 / n
    means = np.linspace(max(centre - 6 * spread, 1e-3), centre + 8 * spread, 600)
    if MODEL == "poisson":                # prior 1/sqrt(mean) is the Jeffreys prior
        logp, sizes = ((s - 0.5) * np.log(means) - n * means)[None], None
    else:                                 # negative binomial: variance = mean + mean^2 / size
        sizes = np.geomspace(0.25, 60, 26)[:, None]
        logp = (gammaln(y + sizes).sum(1) - n * gammaln(sizes[:, 0]))[:, None]
        logp = logp + n * sizes * np.log(sizes / (sizes + means)) + s * np.log(means / (sizes + means)) - 0.5 * np.log(means)
    return means, sizes, np.exp(logp - logsumexp(logp))


def interval(means, weight, level, kind):
    quantile = lambda p: np.interp(p, np.cumsum(weight), means)
    if kind == "equal-tailed":
        return quantile((1 - level) / 2), quantile((1 + level) / 2)
    left = np.linspace(0, 1 - level, 400)            # highest density = the shortest one
    low, high = quantile(left), quantile(left + level)
    i = np.argmin(high - low)
    return low[i], high[i]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
y = observe(rng, N)
means, sizes, p = posterior(y)
weight = p.sum(0)
low, high = interval(means, weight, LEVEL, INTERVAL)

# fake data: a plausible parameter first, then a whole dataset from it
cell = rng.choice(p.size, FAKES, p=p.ravel())
rate = np.repeat(means[cell % len(means)][:, None], N, axis=1)
if MODEL != "poisson":
    size = sizes[cell // len(means)]
    rate = rng.gamma(size, rate / size)
fakes = rng.poisson(rate)
T = STATISTICS[STATISTIC]
t_real, t_fake = T(y), T(fakes)
p_value = np.mean(t_fake >= t_real - 1e-12)

# honesty check: how often does the interval contain the truth in repeated studies?
hits = 0
for _ in range(400):
    m, _, q = posterior(observe(rng, N))
    lo, hi = interval(m, q.sum(0), LEVEL, INTERVAL)
    hits += lo <= TRUE_MEAN <= hi

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), layout="constrained")
density = weight / (means[1] - means[0])
inside = (means >= low) & (means <= high)
ax[0].plot(means, density)
ax[0].fill_between(means[inside], density[inside], alpha=0.3, label=f"{LEVEL:.0%} interval ({INTERVAL})")
ax[0].axvline(TRUE_MEAN, color="k", ls=":", label="true average")
ax[0].set(title=f"posterior of the average, {MODEL} model", xlabel="average tickets per day",
          xlim=np.interp([0.0005, 0.9995], np.cumsum(weight), means) + [-0.15, 0.15])
ax[0].legend()

values = np.arange(max(y.max(), np.quantile(fakes.max(1), 0.95)).astype(int) + 1)
counts = (fakes[:, :, None] == values).sum(1)
q5, q50, q95 = np.quantile(counts, [0.05, 0.5, 0.95], axis=0)
ax[1].bar(values, (y[:, None] == values).sum(0), 0.85, alpha=0.5, label="your data")
ax[1].errorbar(values, q50, [q50 - q5, q95 - q50], fmt="o", color="C1", lw=3, label="fakes: median and 90% range")
ax[1].set(title="does the model reproduce the data?", xlabel="tickets in a day", ylabel="number of days")
ax[1].legend()

ax[2].hist(t_fake, bins=40, color="C1", alpha=0.5, label=f"{FAKES} fake datasets")
ax[2].axvline(t_real, lw=3, label=f"your data (p = {p_value:.3f})")
ax[2].set(title=f"check statistic: {STATISTIC}", xlabel=STATISTIC, ylabel="fakes")
ax[2].legend()

print(f"data                  mean {y.mean():.2f}, variance {y.var(ddof=1):.2f}, zeros {np.mean(y == 0):.0%}")
print(f"{LEVEL:.0%} interval          {low:.2f} to {high:.2f}")
print(f"{STATISTIC:<21} {t_real:.2f}, predictive p-value {p_value:.3f}")
print(f"real coverage         {hits / 400:.0%} of 400 repeated studies (should be {LEVEL:.0%})")
plt.show()
