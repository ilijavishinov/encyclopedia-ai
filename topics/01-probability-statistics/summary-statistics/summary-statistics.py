"""Summary statistics & robust statistics: who can be fooled by bad data?

Computes mean, median, trimmed mean, SD and MAD for 20 delivery times, then measures how they react
when one value moves, when more values are bad, and when the noise has fat tails.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

# --- knobs (same as on the page) ---------------------------------------
BAD_POINTS = 2      # how many of the 20 values are replaced by a bad one (0 to 12)
BAD_VALUE = 100     # minutes
TRIM = 0.2          # fraction cut off at EACH end (0 to 0.45)
N = 20
SEED = 11

rng = np.random.default_rng(SEED)
clean = rng.normal(30, 4, N)                 # ordinary delivery times, in random order


def trimmed_mean(x, alpha):
    """Drop the g smallest and the g largest values, average the rest."""
    g = int(alpha * len(x) + 1e-9)
    return np.sort(x)[g:len(x) - g].mean()


def mad(x):
    """Typical distance from the median, scaled to match the SD on normal data."""
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def iqr_spread(x):
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return (q3 - q1) / 1.349


def contaminate(x, m):
    x = x.copy()
    x[:m] = BAD_VALUE + 0.8 * np.arange(m)
    return x


CENTRES = {"mean": np.mean, f"{TRIM:.0%}-trimmed mean": lambda x: trimmed_mean(x, TRIM), "median": np.median}
COLORS = {name: c for name, c in zip(CENTRES, ["C7", "C2", "C0"])}


def large_sample_variance(eps):
    """n * Var of (mean, trimmed mean, median) when a share eps of N(0,1) data has SD 3 instead."""
    def pdf(x):
        return (1 - eps) * stats.norm.pdf(x) + eps * stats.norm.pdf(x, scale=3)

    def cdf(x):
        return (1 - eps) * stats.norm.cdf(x) + eps * stats.norm.cdf(x, scale=3)

    mean = 1 + 8 * eps                       # plain variance of the mixture
    median = 1 / (4 * pdf(0)**2)             # depends only on the density at the centre
    if TRIM < 0.01:
        return mean, mean, median
    q = brentq(lambda x: cdf(x) - (1 - TRIM), 0, 15)        # the trimming point
    inside = 2 * quad(lambda x: x * x * pdf(x), 0, q)[0]
    return mean, (inside + 2 * TRIM * q * q) / (1 - 2 * TRIM)**2, median


# --- compute ------------------------------------------------------------
x = contaminate(clean, BAD_POINTS)
positions = np.linspace(10, 130, 241)        # move the first point along the axis
moved = np.tile(x, (len(positions), 1))
moved[:, 0] = positions
counts = np.arange(13)                       # more and more bad points
eps = np.linspace(0, 0.3, 61)
variances = np.array([large_sample_variance(e) for e in eps])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["move", "break"], ["noise", "noise"]],
                             figsize=(9, 9), layout="constrained")
a = ax["data"]
a.scatter(x[BAD_POINTS:], rng.uniform(0.05, 0.4, N - BAD_POINTS), color="0.4", label="good point")
a.scatter(x[:BAD_POINTS], rng.uniform(0.05, 0.4, BAD_POINTS), color="C1", label="bad point")
for name, f in CENTRES.items():
    a.plot([f(x)] * 2, [0, 0.6], color=COLORS[name], label=name)
spreads = [("SD around the mean", np.mean(x), x.std(ddof=1), "C7"),
           ("1.4826·MAD around the median", np.median(x), mad(x), "C0"),
           ("IQR/1.349 around the median", np.median(x), iqr_spread(x), "C6")]
for y, (name, centre, width, color) in zip([0.95, 0.83, 0.71], spreads):
    a.plot([centre - width, centre + width], [y, y], color=color, lw=5, alpha=0.7)
    a.text(centre + width + 2, y, f"{name}: {width:.1f}", va="center", fontsize=8.5)
a.set(title="20 delivery times", xlabel="minutes", yticks=[], ylim=(0, 1.05), xlim=(10, 130))
a.legend(loc="upper right")

for i, (name, f) in enumerate(CENTRES.items()):
    ax["move"].plot(positions, [f(row) for row in moved], color=COLORS[name], label=name)
    ax["break"].plot(counts / N, [f(contaminate(clean, m)) for m in counts], color=COLORS[name])
    ax["noise"].plot(eps, variances[:, i], color=COLORS[name], label=name)
ax["move"].axvline(x[0], color="k", ls=":", lw=1)
ax["move"].set(title="sensitivity: move one point", xlabel="position of that point", ylabel="estimate")
ax["break"].axvline(0.5, color="0.5", ls="--", lw=1)
ax["break"].set(title="breakdown: more and more bad points", xlabel="share of bad points", ylabel="estimate")
ax["break"].xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
ax["noise"].set(title="noise of each estimate when some data has 3× the spread",
                xlabel="share of wide observations", ylabel="n × variance")
ax["noise"].xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
ax["noise"].legend()

summaries = CENTRES | {"SD": lambda v: v.std(ddof=1), "1.4826·MAD": mad, "IQR/1.349": iqr_spread}
print(f"{'':<22}{'clean':>8}{f'{BAD_POINTS} bad':>8}")
for name, f in summaries.items():
    print(f"{name:<22}{f(clean):>8.1f}{f(x):>8.1f}")
print("\nn × variance (mean, trimmed, median), exact for large samples")
for e in (0, 0.1):
    print(f"  {e:>4.0%} wide data      " + "  ".join(f"{v:.2f}" for v in large_sample_variance(e)))
plt.show()
