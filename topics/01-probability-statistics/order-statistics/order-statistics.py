"""Order statistics: how the k-th smallest of n draws behaves.

Draws many samples, sorts each one and keeps its k-th value, then compares the histogram
with the exact density that follows from counting how many draws fall below and above x.
"""
from math import comb

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, ndtr, xlogy

# --- knobs (same as on the page) ---------------------------------------
DISTRIBUTION = "uniform"  # uniform, exponential, normal
N = 9                     # sample size
K = 5                     # rank: 1 = minimum, N = maximum
SHOW_ALL = False          # also draw the densities of the other order statistics
SAMPLES = 4000
SEED = 1


def normal_pdf(x):
    return np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)


rng = np.random.default_rng(SEED)
DISTRIBUTIONS = {  # name: (density f, CDF F, random draws, range to plot, range that holds all the mass)
    "uniform": (np.ones_like, lambda x: x, rng.random, (0, 1), (0, 1)),
    "exponential": (lambda x: np.exp(-x), lambda x: -np.expm1(-x), rng.standard_exponential,
                    (0, np.log(N) + 5.5), (0, np.log(N) + 30)),
    "normal": (normal_pdf, ndtr, rng.standard_normal, (-3.8, 3.8), (-9, 9)),
}
f, F, draw, plot_range, full_range = DISTRIBUTIONS[DISTRIBUTION]


def order_density(x, k, n):
    """k-1 draws below x, n-k above, one at x, times the number of ways to assign these roles."""
    ways = gammaln(n + 1) - gammaln(k) - gammaln(n - k + 1)
    return np.exp(ways + xlogy(k - 1, F(x)) + xlogy(n - k, 1 - F(x))) * f(x)


# --- compute ------------------------------------------------------------
k = min(K, N)
samples = np.sort(draw((SAMPLES, N)), axis=1)
kth = samples[:, k - 1]

# exact mean and sd by numerical integration
grid = np.linspace(*full_range, 20001)
density = order_density(grid, k, N)
mean = np.trapezoid(grid * density, grid)
sd = np.sqrt(np.trapezoid((grid - mean)**2 * density, grid))

# X_(k) is below the median when at least k of N fair coins show heads, whatever the distribution
below_median = sum(comb(N, j) for j in range(k, N + 1)) / 2**N

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[1, 3], layout="constrained")
x = np.linspace(*plot_range, 600)
top.fill_between(x, f(x) / f(x).max(), color="C0", alpha=0.12, label="density of one draw")
top.plot(samples[-1], np.full(N, 0.4), "o", color="C0", label=f"one sample of n = {N}")
top.plot(kth[-1], 0.4, "o", color="C1", ms=12, label=f"its value of rank {k}")
top.set(xlim=plot_range, ylim=(0, 1.1), yticks=[])
top.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)

ax.hist(kth, bins=45, range=plot_range, density=True, color="0.85", label=f"{SAMPLES} simulated values")
if SHOW_ALL:
    others = [order_density(x, j, N) for j in range(1, N + 1) if j != k]
    for i, curve in enumerate(others):
        ax.plot(x, curve, "C6", lw=0.9, alpha=0.6, label="the other ranks" if i == 0 else None)
ax.plot(x, f(x), "C0--", label="density of one draw")
ax.plot(x, order_density(x, k, N), "C1", lw=2.5, label=f"exact density of rank {k}")
ax.axvline(mean, color="C1", ls=":", lw=1.2, label="its mean")
ax.set(xlim=plot_range, ylim=(0, None), xlabel=f"value of the draw with rank {k}", ylabel="density")
ax.legend()

print(f"{DISTRIBUTION}, n = {N}, k = {k}")
print(f"mean of X_(k)         exact {mean:.3f}   simulated {kth.mean():.3f}")
print(f"sd of X_(k)           exact {sd:.3f}   simulated {kth.std(ddof=1):.3f}")
print(f"P(X_(k) <= median)    {below_median:.4f}")
print(f"mean of F(X_(k))      k / (n + 1) = {k / (N + 1):.3f}   simulated {F(kth).mean():.3f}")
plt.show()
