"""Extreme value theory: what does the largest of many values look like?

Compares the exact distribution of a rescaled block maximum with its limit law, then fits
a Gumbel distribution to annual maxima and extrapolates to the 100-year level.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, ndtri

# --- knobs (same as on the page) ---------------------------------------
PARENT = "exponential"  # exponential, normal, Pareto, uniform (distribution of the daily values)
BLOCK = 10              # block size m in the top plot (2 to 1000)
YEARS = 50              # years of daily data in the bottom plot
SEED = 1


def normal_pdf(x):
    return np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)


def exponential_pdf(x):
    return np.where(x >= 0, np.exp(-np.maximum(x, 0)), 0)


def normal_scaling(m):
    b = ndtri(1 - 1 / m)
    return 1 / (m * normal_pdf(b)), b


# name: (CDF F, density f, quantile function Q, scale and shift (a, b) for block size m, limit law)
PARENTS = {
    "exponential": (lambda x: 1 - np.exp(-np.maximum(x, 0)), exponential_pdf,
                    lambda p: -np.log(1 - p), lambda m: (1, np.log(m)), "Gumbel"),
    "normal": (ndtr, normal_pdf, ndtri, normal_scaling, "Gumbel"),
    "Pareto": (lambda x: 1 - np.maximum(x, 1.0)**-2, lambda x: np.where(x < 1, 0, 2 * np.maximum(x, 1.0)**-3),
               lambda p: (1 - p)**-0.5, lambda m: (np.sqrt(m), 0), "Fréchet"),
    "uniform": (lambda x: np.clip(x, 0, 1), lambda x: ((x >= 0) & (x <= 1)) * 1.0,
                lambda p: p, lambda m: (1 / m, 1), "reversed Weibull"),
}


def frechet_cdf(z):
    return np.where(z > 0, np.exp(-np.maximum(z, 1e-9)**-2), 0)


LIMITS = {         # the three possible limits: (CDF G, density g, range of z to plot)
    "Gumbel": (lambda z: np.exp(-np.exp(-z)), lambda z: np.exp(-z - np.exp(-z)), (-3, 7)),
    "Fréchet": (frechet_cdf, lambda z: 2 * np.maximum(z, 1e-9)**-3 * frechet_cdf(z), (0, 6)),
    "reversed Weibull": (lambda z: np.exp(np.minimum(z, 0)), lambda z: exponential_pdf(-z), (-5, 0.6)),
}
F, f, Q, scaling, limit_name = PARENTS[PARENT]
G, g, z_range = LIMITS[limit_name]

# --- compute: block maximum against its limit ---------------------------
a, b = scaling(BLOCK)


def exact_cdf(z):
    return F(a * z + b)**BLOCK              # the maximum is below x only if all m values are


def exact_pdf(z):
    return a * BLOCK * F(a * z + b)**(BLOCK - 1) * f(a * z + b)


z = np.linspace(z_range[0] - 5, z_range[1] + 20, 4000)
ks_distance = abs(exact_cdf(z) - G(z)).max()

# --- compute: Gumbel fit to the annual maxima ---------------------------
days = Q(np.random.default_rng(SEED).random((YEARS, 365)))       # inverse-CDF sampling
maxima = np.sort(days.max(axis=1))[::-1]
sigma = maxima.std() * np.sqrt(6) / np.pi                        # method of moments
mu = maxima.mean() - 0.5772 * sigma


def gumbel_level(T):
    return mu - sigma * np.log(-np.log(1 - 1 / T))


def true_level(T):
    """The value with F(x)^365 = 1 - 1/T."""
    return Q((1 - 1 / T)**(1 / 365))


# --- draw ---------------------------------------------------------------
fig, (top, low) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
z = np.linspace(*z_range, 700)
top.plot(z, exact_pdf(z), "C0", lw=2.4, label=f"exact: maximum of {BLOCK} {PARENT} values")
top.fill_between(z, exact_pdf(z), color="C0", alpha=0.2)
top.plot(z, g(z), "C1--", lw=2.2, label=f"limit: {limit_name}")
top.set(xlim=z_range, ylim=(0, 1.15 * min(3, max(exact_pdf(z).max(), g(z).max()))),
        xlabel="z = (maximum − b) / a", ylabel="density")
top.legend(loc="upper left" if limit_name == "reversed Weibull" else "upper right")

T = np.logspace(np.log10(1.05), 3, 200)
low.plot((YEARS + 1) / np.arange(1, YEARS + 1), maxima, "o", ms=5, color="C0", label=f"{YEARS} annual maxima")
low.plot(T, true_level(T), "k", lw=2.2, label="true return level")
low.plot(T, gumbel_level(T), "C1--", lw=2.2, label="Gumbel fit to the maxima")
low.axvline(100, color="0.5", ls=":", lw=1.2)
if PARENT == "uniform":
    low.axhline(1, color="C7", ls=":", label="ceiling: no value can exceed 1")
low.set(xscale="log", xlim=(1, 1000), xlabel="return period T (years)", ylabel="annual maximum")
low.legend(loc="lower right" if PARENT == "uniform" else "upper left")

print(f"{PARENT} parent, block size {BLOCK}: a = {a:.3f}, b = {b:.3f}")
print(f"largest gap between the exact CDF and the {limit_name} limit: {ks_distance:.4f}\n")
print(f"100-year level from {YEARS} years of daily data")
print(f"  truth       {true_level(100):.3f}")
print(f"  Gumbel fit  {gumbel_level(100):.3f}   (fit / truth = {gumbel_level(100) / true_level(100):.3f})")
plt.show()
