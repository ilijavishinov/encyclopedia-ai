"""Variance reduction: the same answer with far less noise.

Compares plain Monte Carlo with antithetic pairs, a control variate and
stratified sampling on the same number of function evaluations.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "exp"       # exp (e^u), call (payoff of a share option), hump (sin(pi u))
N = 16                # function evaluations per estimate (even)
BETA_FACTOR = 1.0     # strength of the control variate, as a multiple of the best value
REPEATS = 20000       # how often the whole experiment is repeated
SEED = 3


def price(u):
    """Discounted share price in one year (start 100, 5% interest, 20% volatility); its mean is 100."""
    return 100 * np.exp(-0.02 + 0.2 * norm.ppf(u))


PROBLEMS = {          # name: (f, control g, exact mean of g, name of g)
    "exp": (np.exp, lambda u: u, 0.5, "u"),
    "call": (lambda u: np.maximum(price(u) - 100 * np.exp(-0.05), 0), price, 100.0, "share price"),
    "hump": (lambda u: np.sin(np.pi * u), lambda u: u, 0.5, "u"),
}
f, g, g_mean, g_name = PROBLEMS[PROBLEM]


def integral(h, nodes=20000):
    """Accurate integral of h over [0, 1]; the substitution u = t²(3 - 2t) adds nodes near both ends."""
    t = (np.arange(nodes) + 0.5) / nodes
    return np.mean(h(t * t * (3 - 2 * t)) * 6 * t * (1 - t))


# --- exact moments ------------------------------------------------------
mean = integral(f)
var_f = integral(lambda u: (f(u) - mean)**2)
var_g = integral(lambda u: (g(u) - g_mean)**2)
cov_fg = integral(lambda u: (f(u) - mean) * (g(u) - g_mean))
cov_twins = integral(lambda u: (f(u) - mean) * (f(1 - u) - mean))
best_beta = cov_fg / var_g
beta = BETA_FACTOR * best_beta
inside = (np.arange(N)[:, None] + (np.arange(400) + 0.5) / 400) / N        # fine grid inside every slice

exact = {
    "plain Monte Carlo": var_f / N,
    "antithetic pairs": (var_f + cov_twins) / N,
    "control variate": (var_f - 2 * beta * cov_fg + beta**2 * var_g) / N,
    "stratified": f(inside).var(axis=1).sum() / N**2,
}

# --- the four estimators, REPEATS times each ----------------------------
rng = np.random.default_rng(SEED)
u = rng.random((REPEATS, N))
half = u[:, :N // 2]
slices = (np.arange(N) + rng.random((REPEATS, N))) / N
estimates = {
    "plain Monte Carlo": f(u).mean(axis=1),
    "antithetic pairs": (f(half) + f(1 - half)).mean(axis=1) / 2,
    "control variate": (f(u) - beta * (g(u) - g_mean)).mean(axis=1),
    "stratified": f(slices).mean(axis=1),
}

# --- draw ---------------------------------------------------------------
colors = dict(zip(exact, ["C0", "C2", "C1", "C6"]))
fig = plt.figure(figsize=(9, 8), layout="constrained")
upper, lower = fig.subfigures(2, 1, height_ratios=[1, 1.15])
ax = upper.subplots(1, 3, sharey=True)
t = np.linspace(0.001, 0.999, 500)
for a in ax:
    a.plot(t, f(t), "C0", lw=2)
    a.axhline(mean, color="k", ls="--", lw=1)
    a.set_xlabel("u")
for first in half[0]:                                      # one experiment of each kind
    ax[0].plot([first, 1 - first], [f(first), f(1 - first)], "o-", color="C2", lw=1, ms=5)
corrected = f(t) - beta * (g(t) - g_mean)
ax[1].plot(t, corrected, "C1", lw=2)
ax[1].plot(u[0], f(u[0]) - beta * (g(u[0]) - g_mean), "o", color="C1", ms=5)
ax[2].vlines(np.arange(N + 1) / N, *ax[0].get_ylim(), color="C6", lw=0.8, alpha=0.4)
ax[2].plot(slices[0], f(slices[0]), "o", color="C6", ms=5)
for a, title in zip(ax, ["antithetic pairs", f"control variate: f − β({g_name} − mean)", "stratified"]):
    a.set_title(title)
ax[0].set_ylabel("f(u)")

rows = lower.subplots(4, 1, sharex=True)
limit = 3.4 * np.sqrt(exact["plain Monte Carlo"])
for a, (name, values) in zip(rows, estimates.items()):
    a.hist(values - mean, bins=np.linspace(-limit, limit, 90), color=colors[name])
    a.axvline(0, color="k", ls="--", lw=1)
    a.set(yticks=[], xlim=(-limit, limit))
    a.set_ylabel(f"{name}\nsd {np.sqrt(exact[name]):.4f}", rotation=0, ha="right", va="center")
rows[0].set_title(f"error of the finished estimate, {N} evaluations, {REPEATS:,} repetitions")
rows[-1].set_xlabel("estimate − exact mean")

print(f"exact mean      {mean:.4f}")
print(f"corr(f, g)      {cov_fg / np.sqrt(var_f * var_g):.3f},  best beta {best_beta:.3f}")
print(f"{'':<20}exact sd   simulated sd   1 draw is worth")
for name, values in estimates.items():
    gain = exact["plain Monte Carlo"] / exact[name]
    print(f"{name:<20}{np.sqrt(exact[name]):<11.5f}{values.std():<15.5f}{gain:.4g}")
plt.show()
