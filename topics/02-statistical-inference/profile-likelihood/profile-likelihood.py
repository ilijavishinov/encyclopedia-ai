"""Profile likelihood.

Draws a two-parameter log-likelihood surface, follows its ridge (the nuisance parameter
re-fitted for every candidate value), and compares profile, slice and Wald intervals.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
MODEL = "gamma"   # gamma: shape (scale), normal: mean (sd), enzyme: half-saturation K (maximum rate V)
N = 20            # sample size
TOP_DOSE = 8.0    # enzyme only: highest dose tested; try 1.5
SEED = 3
REPEATS = 400     # simulated datasets for the coverage
CUT = 1.9207      # half the 95% point of a chi-square with one degree of freedom

TRUTH = {"gamma": (3.0, 1.0), "normal": (1.0, 1.0), "enzyme": (2.0, 1.0)}[MODEL]
NAMES = {"gamma": ("shape k", "scale"), "normal": ("mean", "sd"), "enzyme": ("K", "V")}[MODEL]
LOW, HIGH = {"gamma": (0.05, 60), "normal": (-9, 11), "enzyme": (0.02, 400)}[MODEL]
dose = TOP_DOSE * (np.arange(N) % 8 + 1) / 8
NOISE = 0.06      # known measurement error of the enzyme experiment


def simulate(rng):
    if MODEL == "gamma":
        return rng.gamma(*TRUTH, N)
    if MODEL == "normal":
        return rng.normal(*TRUTH, N)
    return dose / (2 + dose) + rng.normal(0, NOISE, N)


def loglik(theta, nu, data):
    """Log-likelihood; theta and nu may be grids of the same shape."""
    theta, nu = np.asarray(theta, float)[..., None], np.asarray(nu, float)[..., None]
    if MODEL == "gamma":
        terms = (theta - 1) * np.log(data) - data / nu - theta * np.log(nu) - gammaln(theta)
    elif MODEL == "normal":
        terms = -np.log(nu) - 0.5 * ((data - theta) / nu) ** 2
    else:
        terms = -0.5 * ((data - nu * dose / (theta + dose)) / NOISE) ** 2
    return terms.sum(-1)


def best_nuisance(theta, data):
    """The ridge: the nuisance value that fits best when theta is held fixed."""
    theta = np.asarray(theta, float)
    if MODEL == "gamma":
        return data.mean() / theta
    if MODEL == "normal":
        return np.sqrt(data.var() + (data.mean() - theta) ** 2)
    f = dose / (theta[..., None] + dose)
    return (f * data).sum(-1) / (f**2).sum(-1)


def profile(theta, data):
    return loglik(theta, best_nuisance(theta, data), data)


def fit(data):
    """Overall best values, and the standard error from the curvature of the profile."""
    grid = np.linspace(LOW, HIGH, 60) if MODEL == "normal" else np.geomspace(LOW, HIGH, 60)
    i = np.clip(np.argmax(profile(grid, data)), 1, 58)
    t = minimize_scalar(lambda v: -profile(v, data), bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                        options={"xatol": 1e-8}).x
    h = max(1e-3, 0.01 * abs(t))
    curvature = (2 * profile(t, data) - profile(t + h, data) - profile(t - h, data)) / h**2
    return t, float(best_nuisance(t, data)), 1 / np.sqrt(max(curvature, 1e-12))


def interval(height, peak):
    """Where a curve (0 at its peak) drops below -CUT on each side (infinity if it never does)."""
    f = lambda v: height(v) + CUT
    left = brentq(f, LOW, peak) if f(LOW) < 0 else LOW
    return left, brentq(f, peak, HIGH) if f(HIGH) < 0 else np.inf


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
data = simulate(rng)
theta, nu, se = fit(data)
top = loglik(theta, nu, data)
intervals = {"profile": interval(lambda v: profile(v, data) - top, theta),
             "slice": interval(lambda v: loglik(v, nu, data) - top, theta),
             "Wald": (theta - 1.96 * se, theta + 1.96 * se)}

hits = np.zeros(3)                  # does each 95% interval contain the true value?
for _ in range(REPEATS):
    d = simulate(rng)
    t, v, s = fit(d)
    best = loglik(t, v, d)
    hits += [best - profile(TRUTH[0], d) <= CUT, best - loglik(TRUTH[0], v, d) <= CUT,
             abs(t - TRUTH[0]) <= 1.96 * s]

# --- draw ---------------------------------------------------------------
left, right = intervals["profile"]
right = min(right, theta + 6 * (theta - left))
x = np.linspace(max(left - 0.35 * (right - left), LOW), right + 0.4 * (right - left), 300)
ridge = best_nuisance(np.linspace(left, right, 50), data)
y = np.linspace(max(0.02, ridge.min() - 0.5 * np.ptp(ridge) - 0.1 * nu),
                ridge.max() + 0.5 * np.ptp(ridge) + 0.1 * nu, 300)
surface = loglik(*np.meshgrid(x, y), data) - top

fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8.5), sharex=True, height_ratios=[1.3, 1], layout="constrained")
a.pcolormesh(x, y, np.exp(surface / 3.5), vmax=2, rasterized=True)
a.contour(x, y, surface, levels=[-CUT], colors="k", linestyles="solid")
a.plot(x, best_nuisance(x, data), color="C2", lw=2.5, label=f"ridge: best {NAMES[1]} for each {NAMES[0]}")
a.plot(np.clip(intervals["slice"], x[0], x[-1]), [nu, nu], color="C1", lw=4,
       label=f"slice: {NAMES[1]} frozen at its estimate")
for end in intervals["profile"]:
    if np.isfinite(end):
        a.plot([end, end], [y[0], best_nuisance(end, data)], "--", color="C2")
a.plot(theta, nu, "o", color="C7", label="estimate")
a.plot(*TRUTH, "kx", ms=9, mew=2, label="truth")
a.set(ylim=(y[0], y[-1]), ylabel=NAMES[1], title="log-likelihood surface; black: within 1.92 of the peak")
a.grid(False)
a.legend()
curves = {"profile": profile(x, data) - top, "slice": loglik(x, nu, data) - top,
          "Wald": -0.5 * ((x - theta) / se) ** 2}
for row, ((name, curve), color) in enumerate(zip(curves.items(), ["C2", "C1", "C6"])):
    b.plot(x, curve, "--" if name == "Wald" else "-", color=color, lw=2.2, label=name)
    b.plot(np.clip(intervals[name], x[0], x[-1]), [-4.4 - 0.3 * row] * 2, color=color, lw=4)
b.axhline(-CUT, color="0.6", ls="--")
b.axvline(TRUTH[0], color="k", ls=":")
b.set(ylim=(-5.4, 0.4), xlabel=NAMES[0], ylabel="log-likelihood − max",
      title="curves and their 95% intervals (bars)")
b.legend(loc="upper right")

print(f"estimate of {NAMES[0]}: {theta:.2f} (true {TRUTH[0]:g})")
for (name, (lo, hi)), rate in zip(intervals.items(), hits / REPEATS):
    print(f"{name:<8} interval {lo:6.2f} to {hi:6.2f}   contains the truth in {rate:.0%} of repeats")
plt.show()
