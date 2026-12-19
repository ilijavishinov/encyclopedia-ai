"""Kernel density estimation: a smooth curve made of one small bump per data point.

Draws 40 points from a two-humped density, puts a kernel on each of them and adds
the kernels up. Then repeats it with other bandwidths, the knob that matters most.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BANDWIDTH = 0.35     # h: width of every bump, 0.03 to 2
KERNEL = "gaussian"  # gaussian, epanechnikov, box
N = 40               # number of data points
BINS = 16            # bins of the histogram in the background
SHOW_KERNELS = True
SHOW_TRUTH = True    # the density the data came from (off on the page at first)
SEED = 3

KERNELS = {          # each one is a density itself: its area is 1
    "gaussian": lambda u: np.exp(-u**2 / 2) / np.sqrt(2 * np.pi),
    "epanechnikov": lambda u: np.where(abs(u) <= 1, 0.75 * (1 - u**2), 0.0),
    "box": lambda u: np.where(abs(u) <= 1, 0.5, 0.0),
}
kernel = KERNELS[KERNEL]


def make_data(n, rng):
    """60% of the points come from the left hump, 40% from the right one."""
    left = rng.random(n) < 0.6
    return np.where(left, rng.normal(-1.2, 0.6, n), rng.normal(1.6, 0.45, n))


def true_density(x):
    def normal(m, s):
        return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return 0.6 * normal(-1.2, 0.6) + 0.4 * normal(1.6, 0.45)


def bumps(x, data, h):
    """One row per data point: its kernel, scaled so that all rows together have area 1."""
    u = (x - data[:, None]) / h
    return kernel(u) / (len(data) * h)


def silverman(data):
    """Rule of thumb: the spread of the data, shrinking slowly with the number of points."""
    iqr = np.quantile(data, 0.75) - np.quantile(data, 0.25)
    h = 0.9 * min(data.std(ddof=1), iqr / 1.34) * len(data) ** -0.2
    return np.clip(h, 0.03, 2)


def count_modes(f):
    """Number of local peaks. A flat top counts once, a step in a staircase does not count."""
    levels = f[np.r_[True, np.diff(f) != 0]]       # merge neighbours with equal height
    peak = (levels[1:-1] > levels[:-2]) & (levels[1:-1] > levels[2:]) & (levels[1:-1] > 1e-3)
    return peak.sum()


# --- compute ------------------------------------------------------------
data = make_data(N, np.random.default_rng(SEED))
x = np.linspace(-4.5, 4.5, 500)
each = bumps(x, data, BANDWIDTH)
estimate = each.sum(axis=0)
h_rule = silverman(data)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["main"] * 3, ["narrow", "rule", "wide"]], figsize=(9, 7.5),
                             height_ratios=[2, 1], layout="constrained")
main = ax["main"]
main.hist(data, BINS, (-4.5, 4.5), density=True, color="0.88", label="histogram")
if SHOW_KERNELS:
    lines = main.plot(x, each[:200].T, color="C1", lw=0.8, alpha=0.7)
    lines[0].set_label("one kernel per point")
if SHOW_TRUTH:
    main.plot(x, true_density(x), "--", color="0.4", label="true density")
main.plot(x, estimate, color="C0", lw=2.5, label=f"KDE, h = {BANDWIDTH:g}: the sum of the kernels")
main.plot(data, np.zeros(N), "|", color="k", ms=14, label="data")
main.set(title=f"{KERNEL} kernel, n = {N}", xlabel="x", ylabel="density",
         xlim=(-4.5, 4.5), ylim=(0, 1.1 * max(0.6, estimate.max())))
main.legend(loc="upper right")

for name, h, note in [("narrow", 0.1, "too narrow"), ("rule", h_rule, "Silverman's rule"), ("wide", 1.5, "too wide")]:
    f = bumps(x, data, h).sum(axis=0)
    ax[name].plot(x, true_density(x), "--", color="0.4", lw=1)
    ax[name].plot(x, f, color="C0")
    ax[name].set(title=f"{note}: h = {h:.2f}, modes: {count_modes(f)}", xlim=(-4.5, 4.5), ylim=(0, None))

print(f"points              {N}")
print(f"bandwidth h         {BANDWIDTH:.2f}, modes found: {count_modes(estimate)}")
print(f"Silverman's h       {h_rule:.3f}")
print(f"area under the KDE  {np.trapezoid(estimate, x):.3f} (a little can lie outside the plot)")
plt.show()
