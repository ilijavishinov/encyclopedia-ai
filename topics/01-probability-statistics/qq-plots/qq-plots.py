"""Q–Q plots: does the data have the shape you think it has?

Sorts a sample, pairs every value with the matching quantile of a reference distribution, and draws the
range in which each dot would fall 95% of the time if the shape were right.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
DATA = "heavy tails"     # any key of SAMPLERS
REFERENCE = "normal"     # normal, exponential, t3, uniform
N = 100
PERCENTILE = 98.5        # the dot to inspect
SEED = 5

rng = np.random.default_rng(SEED)
SAMPLERS = {
    "normal": lambda: rng.normal(size=N),
    "heavy tails": lambda: rng.standard_t(3, N),
    "light tails": lambda: rng.uniform(-1.7, 1.7, N),
    "right-skewed": lambda: np.exp(rng.normal(0, 0.6, N)),
    "exponential": lambda: rng.exponential(1, N),
    "two peaks": lambda: rng.choice([-1, 1], N) + rng.normal(0, 0.35, N),
    "rounded": lambda: np.round(2 * rng.normal(size=N)) / 2,
    "outliers": lambda: np.where(np.arange(N) % 33 == 5, rng.normal(4.5, 0.6, N), rng.normal(size=N)),
}
REFERENCES = {"normal": stats.norm, "exponential": stats.expon, "t3": stats.t(3), "uniform": stats.uniform}
ref = REFERENCES[REFERENCE]


def qq(x):
    """Sorted data, probability levels and matching reference quantiles."""
    x = np.sort(x)
    p = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    return x, p, ref.ppf(p)


def quartile_line(x):
    """Line through the first and third quartile: unlike least squares, odd tails cannot tilt it."""
    (a, b), (u, v) = np.quantile(x, [0.25, 0.75]), ref.ppf([0.25, 0.75])
    slope = (b - a) / (v - u)
    return a - slope * u, slope


# --- compute ------------------------------------------------------------
x, p, q = qq(SAMPLERS[DATA]())
intercept, slope = quartile_line(x)
k = np.arange(1, N + 1)
# the probability level of the k-th smallest of N values follows a Beta(k, N + 1 - k) distribution
low, high = (intercept + slope * ref.ppf(stats.beta.ppf(t, k, N + 1 - k)) for t in (0.025, 0.975))
outside = (x < low) | (x > high)
i = int(np.clip(round(PERCENTILE / 100 * N - 0.5), 0, N - 1))

# how straight is a plot when the data really is normal? (the 5% cut-off of the correlation test)
normal_r = None
if REFERENCE == "normal":
    sorted_normals = np.sort(rng.normal(size=(4000, N)), axis=1)
    centred, qc = sorted_normals - sorted_normals.mean(1, keepdims=True), q - q.mean()
    normal_r = centred @ qc / (np.linalg.norm(centred, axis=1) * np.linalg.norm(qc))

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(3, 1, figsize=(7.5, 9), height_ratios=[3, 1, 1.4], layout="constrained")
a.fill_between(q, low, high, color="0.5", alpha=0.2, lw=0, label="95% range of each dot")
ends = np.array([q[0], q[-1]]) + np.array([-0.05, 0.05]) * np.ptp(q)
a.plot(ends, intercept + slope * ends, "C1", label="line through the quartiles")
a.scatter(q, x, s=18, color="C0", zorder=3, label="data, one dot per value")
a.scatter(q[i], x[i], s=130, facecolor="none", edgecolor="k", zorder=4)
bottom, top = min(x[0], intercept + slope * ends[0]), max(x[-1], intercept + slope * ends[1])
pad = 0.06 * (top - bottom)
a.set(title=f"{DATA} data against a {REFERENCE} reference", xlabel=f"{REFERENCE} quantile",
      ylabel="sorted data", xlim=ends, ylim=(bottom - pad, top + pad))
a.legend(loc="upper left")

grid = np.linspace(*ends, 400)
b.plot(grid, ref.pdf(grid), "C1")
b.fill_between(grid, ref.pdf(grid), where=grid <= q[i], color="C1", alpha=0.35)
b.set(title=f"reference: {p[i]:.1%} of the area lies below the inspected dot", yticks=[],
      xlim=ends, ylim=(0, None))

_, edges, bars = c.hist(x, int(np.clip(1.6 * np.sqrt(N), 8, 45)), density=True, color="C0", alpha=0.35)
for bar in bars:
    if bar.get_x() + bar.get_width() / 2 <= x[i]:
        bar.set_alpha(0.85)
grid = np.linspace(edges[0], edges[-1], 400)
c.plot(grid, ref.pdf((grid - intercept) / slope) / slope, "C1")
c.axvline(x[i], color="k", ls="--", lw=1)
c.set(title="data: the same share lies below the dashed line", yticks=[], xlabel="value")

print(f"straightness r      {np.corrcoef(q, x)[0, 1]:.4f}")
if normal_r is not None:
    print(f"5% cut-off for r    {np.quantile(normal_r, 0.05):.4f}   (normal samples of this size)")
print(f"outside the band    {outside.sum()} of {N} dots")
print(f"inspected dot       number {i + 1}: value {x[i]:.2f}, "
      f"the line predicts {intercept + slope * q[i]:.2f}")
plt.show()
