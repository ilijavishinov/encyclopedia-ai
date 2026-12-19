"""Expectation, variance & moments: one recipe, "the average of a power of the distance".

Computes mean, variance, skewness and kurtosis by integrating over the density, draws
the integrand of one of them, and shows how noisy its estimates from samples are.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "gamma"      # gamma, lognormal, student t, mixture
SHAPE = 1.0           # gamma: shape k, 0.5 to 20
SIGMA = 0.5           # lognormal: sd of log X, 0.1 to 1
NU = 4.0              # student t: degrees of freedom, 1.5 to 30
MIXTURE = (3.0, 0.5)  # mixture: distance between the two bumps, weight of the left one
ORDER = 3             # moment shown: 1 mean, 2 variance, 3 skewness, 4 kurtosis
N = 1000              # size of each of the 40 samples
SEED = 1

inf, nan = float("inf"), float("nan")
d, w = MIXTURE


def bell(x, m=0.0, s=1.0):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def safe(x):            # avoids log(0); the density there is set to 0
    return np.where(x > 0, x, 1.0)


# name: (title, density, support, plot range, order from which moments stop existing, sampler)
t_constant = np.exp(gammaln((NU + 1) / 2) - gammaln(NU / 2)) / np.sqrt(NU * np.pi)
FAMILIES = {
    "gamma": (f"Gamma(k = {SHAPE:g})",
              lambda x: np.where(x > 0, np.exp((SHAPE - 1) * np.log(safe(x)) - x - gammaln(SHAPE)), 0),
              (0, inf), (0, SHAPE + 8 * np.sqrt(SHAPE) + 3), inf, lambda rng, size: rng.gamma(SHAPE, 1, size)),
    "lognormal": (f"log-normal(σ = {SIGMA:g})", lambda x: np.where(x > 0, bell(np.log(safe(x)), 0, SIGMA) / safe(x), 0),
                  (0, inf), (0, np.exp(4 * SIGMA) + 0.5), inf, lambda rng, size: rng.lognormal(0, SIGMA, size)),
    "student t": (f"Student t(ν = {NU:g})", lambda x: t_constant * (1 + x**2 / NU) ** (-(NU + 1) / 2),
                  (-inf, inf), (-9, 9), NU, lambda rng, size: rng.standard_t(NU, size)),
    "mixture": (f"two bumps, distance {d:g}, left weight {w:g}",
                lambda x: w * bell(x, -d / 2) + (1 - w) * bell(x, d / 2),
                (-inf, inf), (-d / 2 - 4.5, d / 2 + 4.5), inf,
                lambda rng, size: rng.normal(np.where(rng.random(size) < w, -d / 2, d / 2))),
}
title, density, support, plot_range, limit, sample = FAMILIES[FAMILY]


def average(g):
    """E[g(X)]: weight every value of g by the density and add up (integrate)."""
    middle = np.mean(plot_range)                      # split there, so that the integrator sees the peak
    return sum(quad(lambda x: g(x) * density(x), lo, hi, limit=200)[0]
               for lo, hi in [(support[0], middle), (middle, support[1])])


def central_moment(k):
    """E[(X - mean)^k]. With heavy tails the integral is infinite (or, for odd k, undefined)."""
    if k >= limit:
        return nan if k % 2 else inf
    return average(lambda x: (x - mean) ** k)


def sample_moment(x, k):
    """The same recipe for data (one sample per row): averages instead of integrals."""
    m = x.mean(1, keepdims=True)
    var = ((x - m) ** 2).mean(1)
    if k <= 2:
        return m[:, 0] if k == 1 else var * N / (N - 1)
    return ((x - m) ** k).mean(1) / var ** (k / 2)


# --- compute ------------------------------------------------------------
mean = round(average(lambda x: x), 9) + 0.0
variance = central_moment(2)
sd = np.sqrt(variance)
skewness = central_moment(3) / sd**3 if np.isfinite(sd) else nan
kurtosis = central_moment(4) / sd**4 if np.isfinite(sd) else nan
median = brentq(lambda m: quad(density, support[0], m, limit=200)[0] - 0.5, *plot_range)  # half the area
median = round(median, 9) + 0.0

truth = {1: mean, 2: variance, 3: skewness, 4: kurtosis}[ORDER]
name = {1: "mean", 2: "variance", 3: "skewness", 4: "kurtosis"}[ORDER]
estimates = sample_moment(sample(np.random.default_rng(SEED), (40, N)), ORDER)

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(9, 8), height_ratios=[2, 2, 1], layout="constrained")
x = np.linspace(*plot_range, 1000)
f = density(x)
top.plot(x, f, color="C0", lw=2.5)
top.fill_between(x, f, color="C0", alpha=0.18)
if np.isfinite(sd):
    top.axvspan(mean - sd, mean + sd, color="C2", alpha=0.12, lw=0, label="mean ± 1 sd")
top.axvline(mean, color="C1", label=f"mean {mean:.3g}: the balance point")
top.plot(mean, 0, "^", color="C1", ms=14, clip_on=False)
top.axvline(median, color="C2", ls="--", label=f"median {median:.3g}")
top.set(title=title, ylabel="density f(x)", xlim=plot_range, ylim=(0, 1.15 * min(f.max(), 3)))
top.legend(loc="upper right")

standardised = ORDER >= 3 and np.isfinite(sd)
g = ((x - mean) / (sd if standardised else 1)) ** ORDER * f
middle.fill_between(x, np.maximum(g, 0), color="C0", alpha=0.45, lw=0, label="positive contributions")
if ORDER % 2:
    middle.fill_between(x, np.minimum(g, 0), color="C1", alpha=0.45, lw=0, label="negative contributions")
middle.plot(x, g, color="0.4", lw=1.2)
integrand = f"{'z' if standardised else '(x − μ)'}{' ²³⁴'[ORDER - 1].strip()} · f(x)"
area = "0" if ORDER == 1 else f"the {name}" if np.isfinite(truth) else "infinite or undefined"
middle.set(title=f"{integrand}: the total signed area is {area}", xlabel="x", xlim=plot_range)
middle.legend(loc="upper right")

height = np.random.default_rng(5).uniform(0.2, 0.8, 40)                # only to keep the dots apart
bottom.scatter(estimates, height, color="C3", s=25, label="one estimate per sample")
if np.isfinite(truth):
    bottom.axvline(truth, color="k", ls="--", label="true value")
bottom.set(xlabel=f"{name} estimated from 40 samples of {N}", yticks=[], ylim=(0, 1.3))
bottom.legend(loc="upper right", ncols=2)

print(f"mean               {mean:.3f}")
print(f"median             {median:.3f}")
print(f"variance           {variance:.3f}   (standard deviation {sd:.3f})")
print(f"skewness           {round(skewness, 9) + 0.0:.3f}")
print(f"excess kurtosis    {kurtosis - 3:.3f}   (inf = infinite, nan = undefined)")
print(f"40 estimates of the {name}: {estimates.min():.3f} to {estimates.max():.3f}")
plt.show()
