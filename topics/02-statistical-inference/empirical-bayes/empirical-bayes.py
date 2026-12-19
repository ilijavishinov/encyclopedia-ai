"""Empirical Bayes.

Learns the distribution of hidden rates from many observed counts in three ways (Robbins'
formula, a gamma prior, a free-form prior) and uses it to improve each unit's estimate.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import gamma, nbinom, poisson

# --- knobs (same as on the page) ---------------------------------------
SOURCE = "two kinds"  # two kinds, gamma, uniform, identical, insurance
MEAN_RATE = 1.5   # average true rate (simulated sources)
UNITS = 10_000    # number of units (simulated sources)
EM_STEPS = 600    # steps for the free-form prior
SEED = 2

# Claims per car policy in one year: 7840 people had 0 claims, 1317 had 1, ... (Efron & Hastie, 2016)
INSURANCE = [7840, 1317, 239, 42, 14, 4, 4, 1]


def true_rates(rng, n):
    m = MEAN_RATE
    return {"two kinds": lambda: np.where(rng.random(n) < 0.75, 0.4 * m, 2.8 * m),
            "gamma": lambda: rng.gamma(1.5, m / 1.5, n),
            "uniform": lambda: rng.uniform(0, 2 * m, n), "identical": lambda: np.full(n, m)}[SOURCE]()


def robbins(counts):
    """(x + 1) * N[x+1] / N[x]: no prior needed at all."""
    following = np.r_[counts[1:], 0]
    return np.divide((np.arange(len(counts)) + 1) * following, counts, out=np.full(len(counts), np.nan),
                     where=counts > 0)


def fit_gamma(counts):
    """Maximum likelihood for a gamma prior (shape a, rate b): the counts are then negative binomial."""
    x = np.arange(len(counts))
    mean = counts @ x / counts.sum()
    loss = lambda log_a: -counts @ nbinom.logpmf(x, np.exp(log_a), 1 / (1 + mean / np.exp(log_a)))
    a = np.exp(minimize_scalar(loss, bounds=(np.log(0.02), np.log(5000)), method="bounded").x)
    return a, a / mean


def fit_free_form(counts, grid, steps):
    """EM: a grid point gains weight if it explains the counts better than the current mixture."""
    likelihood = poisson.pmf(np.arange(len(counts))[:, None], grid)      # rows: counts, columns: rates
    prior = np.full(len(grid), 1 / len(grid))
    for _ in range(steps):
        prior *= (counts / (likelihood @ prior)) @ likelihood / counts.sum()
    return prior


def posterior_mean(x, grid, prior):
    like = poisson.pmf(np.asarray(x)[:, None], grid) * prior
    return like @ grid / like.sum(1)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
real = SOURCE == "insurance"
if real:
    counts, top = np.array(INSURANCE), 3.0
else:
    theta = true_rates(rng, UNITS)
    data = rng.poisson(theta)
    counts = np.bincount(data)
    top = max(2, min(1.05 * len(counts), 3.6 * MEAN_RATE + 2))
x = np.arange(len(counts))
edges = top * np.linspace(0, 1, 71) ** 1.3
grid = top * ((np.arange(70) + 0.5) / 70) ** 1.3
prior = fit_free_form(counts, grid, EM_STEPS)
a, b = fit_gamma(counts)
guess = {"own count": x.astype(float), "Robbins": robbins(counts), "gamma prior": (x + a) / (1 + b),
         "free-form prior": posterior_mean(x, grid, prior)}
if not real:          # the best possible answer, from a huge sample of the true prior
    guess["oracle"] = posterior_mean(x, *np.unique(true_rates(rng, 20000), return_counts=True))

# --- draw ---------------------------------------------------------------
color = {"own count": "0.5", "Robbins": "C1", "gamma prior": "C6", "free-form prior": "C0", "oracle": "C2"}
fig, (top_ax, mid, bottom) = plt.subplots(3, 1, figsize=(8, 9.5), height_ratios=[1, 1.4, 1],
                                          layout="constrained")
show = x if real else x[:max(5, (counts >= max(1, 2e-4 * UNITS)).sum())]
top_ax.bar(show, counts[show], color="0.85", label="observed number of units")
top_ax.plot(show, counts.sum() * nbinom.pmf(show, a, b / (1 + b)), color="C6",
            label="expected under the gamma prior")
top_ax.plot(show, counts.sum() * poisson.pmf(show[:, None], grid) @ prior, color="C0",
            label="under the free-form prior")
top_ax.set(yscale="log", ylim=(0.4, None), xlabel="count x", ylabel="units")
top_ax.legend()
for name, values in guess.items():
    style = {"own count": "--", "Robbins": "o"}.get(name, "-")
    behind = {"lw": 5, "alpha": 0.5, "zorder": 1} if name == "oracle" else {}
    mid.plot(show, values[show], style, color=color[name], label=name, **behind)
mid.set(xlabel="count x of one unit", ylabel="best guess of its rate",
        ylim=(0, max(6.5 if real else 0, 0.7 * show[-1])))
mid.legend()
bottom.stairs(prior / prior.max(), edges, fill=True, color="C0", alpha=0.6,
              label=f"free-form prior, {EM_STEPS} EM steps")
r = np.linspace(top / 100, top, 300)
bottom.plot(r, gamma.pdf(r, a, scale=1 / b) / gamma.pdf(r, a, scale=1 / b).max(), color="C6",
            label="fitted gamma")
if not real:
    h, _ = np.histogram(theta, edges)
    bottom.stairs(h / h.max(), edges, color="C2", lw=2, label="true rates of the units (histogram)")
bottom.set(xlabel="true rate", ylabel="prior (scaled)", yticks=[])
bottom.legend()

print(f"fitted gamma prior: shape {a:.2f}, rate {b:.2f}\n")
print(f"{'count':<16}" + "".join(f"{k:>8}" for k in range(6)))
for name, values in guess.items():
    print(f"{name:<16}" + "".join(f"{v:>8.3f}" for v in values[:6]))
if not real:
    print("\naverage squared error over all units")
    for name, values in guess.items():
        print(f"{name:<16}{np.mean((values[data] - theta) ** 2):.3f}")
plt.show()
