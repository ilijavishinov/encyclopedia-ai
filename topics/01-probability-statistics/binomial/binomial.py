"""Binomial distribution: counting successes in n coin flips.

Computes the exact probabilities from the binomial formula, checks them by
really flipping n coins many times, and lays de Moivre's bell curve on top.
"""
from math import comb

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 20              # number of trials, 1 to 100
P = 0.5             # probability of success in one trial, 0.01 to 0.99
EXPERIMENTS = 1000  # how many times all n coins are flipped (0 = no simulation)
SHOW_NORMAL = True  # overlay de Moivre's normal approximation
SEED = 1


def binomial_pmf(k, n, p):
    """(number of orderings with k successes) x (probability of one such ordering)."""
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def normal_pdf(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


# --- compute ------------------------------------------------------------
k = np.arange(N + 1)
pmf = np.array([binomial_pmf(int(i), N, P) for i in k])

# the bars alone give the mean and variance; the short formulas must agree
mean = (k * pmf).sum()
variance = ((k - mean) ** 2 * pmf).sum()
sd = np.sqrt(variance)

# simulation: one row per experiment, one column per coin, 1 = success
rng = np.random.default_rng(SEED)
flips = (rng.random((EXPERIMENTS, N)) < P).astype(int)
successes = flips.sum(axis=1)
frequency = np.bincount(successes, minlength=N + 1) / max(EXPERIMENTS, 1)

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(9, 6), height_ratios=[1, 5], layout="constrained")

if EXPERIMENTS:
    last = flips[-1]
    column, row = np.arange(N) % 50, np.arange(N) // 50
    for value, color, name in [(1, "C0", "success"), (0, "0.8", "failure")]:
        top.scatter(column[last == value], row[last == value], s=90, color=color, label=name)
    top.set(title=f"last experiment: {last.sum()} successes out of {N}", xlim=(-1, max(N, 20) if N < 50 else 50),
            ylim=(1.8, -0.8))
    top.legend(loc="center left", bbox_to_anchor=(1, 0.5))
top.axis("off")

ax.bar(k, pmf, 0.96, color="C0", alpha=0.85, label="exact binomial PMF")
if EXPERIMENTS:
    ax.bar(k, frequency, 0.8, fill=False, edgecolor="C1", lw=2, label=f"simulated ({EXPERIMENTS} experiments)")
if SHOW_NORMAL:
    margin = 0.5 + 0.02 * N
    x = np.linspace(-margin, N + margin, 500)
    ax.plot(x, normal_pdf(x, N * P, np.sqrt(N * P * (1 - P))), "k--", label="normal N(np, np(1−p))")
ax.axvline(N * P, color="0.4", ls=":", lw=1)
ax.set(xlabel="k (successes)", ylabel="P(K = k)", xlim=(-0.5 - 0.02 * N, N + 0.5 + 0.02 * N))
ax.xaxis.get_major_locator().set_params(integer=True)
ax.legend()

bell_is_good = N * P >= 10 and N * (1 - P) >= 10
print(f"bars add up to      {pmf.sum():.6f}")
print(f"mean                {mean:.2f}    formula np       = {N * P:.2f}")
print(f"variance            {variance:.2f}    formula np(1-p)  = {N * P * (1 - P):.2f}")
print(f"standard deviation  {sd:.3f}")
print(f"most likely count   {pmf.argmax()}")
if EXPERIMENTS:
    print(f"simulated mean      {successes.mean():.2f}")
print(f"np and n(1-p) both at least 10 (bell curve fits well)?  {'yes' if bell_is_good else 'no'}")
plt.show()
