"""Box plots, violin plots & ECDFs: same box, different data.

Builds three datasets that share exactly the same five-number summary, then draws them as box plots,
violins (a hand-written kernel density) and empirical distribution functions.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
POINTS_PER_QUARTER = 50   # each group has 4 * this + 1 points
BANDWIDTH = 3.0           # smoothing of the violins
WHISKER = 1.5             # whisker length in units of the IQR
PIN = True                # True: force all groups to the same five numbers; False: plain random samples
DKW_BAND = True           # 95% band around the ECDFs
CURSOR = 45               # where the ECDFs are read off
SEED = 2

FIVE = [13, 40, 50, 60, 87]   # min, Q1, median, Q3, max
rng = np.random.default_rng(SEED)


def half_normal(sd, n):
    return np.abs(rng.normal(0, sd, n))


def coin(a, b):
    return np.where(rng.random(len(a)) < 0.5, a, b)


# One recipe per quarter of the data, so the quartiles are 40 / 50 / 60 by construction.
def one_peak(q, n):           # an ordinary normal distribution with these quartiles
    return rng.normal(50, 14.83, n)


def two_peaks(q, n):
    return [40 - half_normal(5, n), 40 + half_normal(3, n), 60 - half_normal(3, n), 60 + half_normal(5, n)][q]


def three_clumps(q, n):
    tail = np.where(rng.random(n) < 0.2, 11, 1)        # a few stragglers outside the box
    return [40 - half_normal(tail, n), coin(40 + half_normal(1, n), 50 - half_normal(1, n)),
            coin(50 + half_normal(1, n), 60 - half_normal(1, n)), 60 + half_normal(tail, n)][q]


def draw_quarter(recipe, q, n, low, high):
    """Keep drawing until n values lie in the allowed interval (rejection sampling)."""
    kept = np.array([])
    while len(kept) < n:
        v = recipe(q, 200)
        kept = np.r_[kept, v[(v >= low) & (v <= high)]]
    return kept[:n]


def make_group(recipe):
    k = POINTS_PER_QUARTER
    if not PIN:               # each point falls into a random quarter, tails are not cut
        counts = np.bincount(rng.integers(0, 4, 4 * k + 1), minlength=4)
        limits = [(-50, 40), (40, 50), (50, 60), (60, 150)]
        return np.sort(np.concatenate([draw_quarter(recipe, q, counts[q], *limits[q]) for q in range(4)]))
    x = [draw_quarter(recipe, q, k, FIVE[q], FIVE[q + 1]) for q in range(4)]
    x = np.sort(np.r_[np.concatenate(x), FIVE[4]])
    x[::k] = FIVE             # with 4k + 1 points the quartiles are exact data points
    return x


def box_stats(x):
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    reach = WHISKER * (q3 - q1)
    inside = x[(x >= q1 - reach - 1e-9) & (x <= q3 + reach + 1e-9)]
    return {"q1": q1, "med": med, "q3": q3, "whislo": inside.min(), "whishi": inside.max(),
            "fliers": x[(x < inside.min()) | (x > inside.max())]}


def density(x, grid, h):
    """Kernel density estimate: the average of one Gaussian bump per data point."""
    z = (grid[:, None] - x) / h
    return np.exp(-z**2 / 2).mean(1) / (h * np.sqrt(2 * np.pi))


# --- compute ------------------------------------------------------------
groups = {"one peak": make_group(one_peak), "two peaks": make_group(two_peaks),
          "three clumps": make_group(three_clumps)}
boxes = {name: box_stats(x) for name, x in groups.items()}
grid = np.linspace(-5, 105, 400)
n = 4 * POINTS_PER_QUARTER + 1

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(8, 9.5), layout="constrained", sharex=True, height_ratios=[1, 1.3, 1.2])
a, b, c = axes
for i, (name, x) in enumerate(groups.items()):
    y, color = 2 - i, f"C{i}"
    a.bxp([boxes[name]], positions=[y], widths=0.5, orientation="horizontal", manage_ticks=False,
          patch_artist=True, boxprops={"facecolor": color, "alpha": 0.4}, medianprops={"color": "k", "lw": 2.5},
          flierprops={"marker": "o", "ms": 4, "mfc": color, "mec": "none"})
    f = density(x, grid, BANDWIDTH)
    f *= 0.4 / f.max()
    b.fill_between(grid, y - f, y + f, color=color, alpha=0.4)
    b.scatter(x, y + rng.uniform(-0.2, 0.2, n), s=4, color="0.35", alpha=0.6, lw=0)
    xs, F, e = np.r_[0, x, 100], np.r_[0, np.arange(1, n + 1) / n, 1], 1.36 / np.sqrt(n)
    c.step(xs, F, where="post", color=color, label=name)       # climb 1/n at every data point
    if DKW_BAND:
        c.fill_between(xs, (F - e).clip(0), (F + e).clip(0, 1), step="post", color=color, alpha=0.12)
for axis, title in [(a, "box plots"), (b, "violins and raw points")]:
    axis.set(title=title, yticks=[2, 1, 0], yticklabels=groups, ylim=(-0.55, 2.55))
for axis in axes:
    axis.axvline(CURSOR, color="0.5", ls="--", lw=1)
c.set(title="ECDFs: the box is three horizontal cuts", xlabel="value", ylabel="share of data ≤ x",
      xlim=(0, 100))
c.set_yticks([0, 0.25, 0.5, 0.75, 1])
c.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
c.legend(loc="lower right")

print(f"{n} points per group")
print(f"{'':<14}{'median':>8}{'IQR':>7}{f'≤ {CURSOR}':>8}{'45–55':>8}{'beyond whiskers':>17}")
for name, x in groups.items():
    s = boxes[name]
    print(f"{name:<14}{s['med']:>8.1f}{s['q3'] - s['q1']:>7.1f}{np.mean(x <= CURSOR):>8.0%}"
          f"{np.mean((x > 45) & (x <= 55)):>8.0%}{len(s['fliers']):>17}")
plt.show()
