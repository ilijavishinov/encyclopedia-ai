"""Random variables: PMF, PDF and CDF.

Shows one random variable as bars (PMF) or a curve (PDF) and as its running total
(CDF), reads the probability of an interval from each, and compares with a sample.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

# --- knobs (same as on the page) ---------------------------------------
VARIABLE = "dice"  # dice, flips, normal, exponential, uniform, rain
A, B = 4.0, 8.0    # the interval (A, B], anywhere in 0 to 12
N = 100            # sample size, 10 to 10000
SHOW_BAND = True   # 95% DKW band around the true CDF
SEED = 1

dice, flips = np.arange(2, 13), np.arange(1, 200)

# title, {value: probability} of the jumps, density between them, sampler
VARIABLES = {
    "dice": ("sum of two dice (discrete)", dict(zip(dice, (6 - abs(dice - 7)) / 36)), None,
             lambda rng: rng.integers(1, 7, (N, 2)).sum(1)),
    "flips": ("flips until the first head, p = 0.3 (discrete)", dict(zip(flips, 0.3 * 0.7 ** (flips - 1.0))), None,
              lambda rng: rng.geometric(0.3, N)),
    "normal": ("normal, mean 6, sd 2 (continuous)", {}, lambda x: np.exp(-((x - 6) ** 2) / 8) / np.sqrt(8 * np.pi),
               lambda rng: rng.normal(6, 2, N)),
    "exponential": ("exponential, mean 2 (continuous)", {}, lambda x: np.where(x >= 0, 0.5 * np.exp(-x / 2), 0),
                    lambda rng: rng.exponential(2, N)),
    "uniform": ("uniform on (5, 5.5) (continuous)", {}, lambda x: np.where((x >= 5) & (x <= 5.5), 2.0, 0),
                lambda rng: rng.uniform(5, 5.5, N)),
    "rain": ("daily rain: 40% dry days (mixed)", {0: 0.4}, lambda x: np.where(x >= 0, 0.2 * np.exp(-x / 3), 0),
             lambda rng: np.where(rng.random(N) < 0.4, 0, rng.exponential(3, N))),
}
title, jumps, density, sample = VARIABLES[VARIABLE]

# area under the density to the left of x, in closed form
AREA = {"normal": lambda x: ndtr((x - 6) / 2), "exponential": lambda x: 1 - np.exp(-np.maximum(x, 0) / 2),
        "uniform": lambda x: np.clip((x - 5) / 0.5, 0, 1), "rain": lambda x: 0.6 * (1 - np.exp(-np.maximum(x, 0) / 3))}


def cdf(x, include_x=True):
    """P(X <= x): add up every jump to the left of x (and at x), plus the area under the density."""
    x = np.asarray(x, float)
    total = AREA[VARIABLE](x) if density else np.zeros_like(x)
    for value, p in jumps.items():
        total = total + p * ((x >= value) if include_x else (x > value))
    return total


def ecdf(x):
    """Fraction of the sample that is <= x."""
    return np.searchsorted(data, x, side="right") / N


# --- compute ------------------------------------------------------------
data = np.sort(sample(np.random.default_rng(SEED)))
a, b = min(A, B), max(A, B)
probability = cdf(b) - cdf(a)
band = np.sqrt(np.log(2 / 0.05) / (2 * N))             # 1.36 / sqrt(N)

# largest gap between the two CDFs; it occurs at a data point, just before or just after its step
before = np.searchsorted(data, data, side="left") / N
gap = max(abs(ecdf(data) - cdf(data)).max(), abs(before - cdf(data, include_x=False)).max())

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
x = np.linspace(-0.5, 12.5, 2601)
if density:
    inside = x[(x >= a) & (x <= b)]
    amounts = data if not jumps else data[data != 0]   # the dry days are not part of the density
    bins = np.linspace(-0.5, 12.5, 53)
    top.hist(amounts, bins, weights=np.full(len(amounts), 1 / (N * 0.25)), color="C1", alpha=0.35, label="sample")
    top.fill_between(inside, density(inside), color="C0", alpha=0.4, lw=0, label="area = P(a < X ≤ b)")
    top.plot(x, density(x), color="C0", lw=2.5, label="density f(x)")
    peak = density(x).max()
    top.set(ylabel="density", ylim=(0, 1.3 * peak))
    for value, p in jumps.items():
        top.annotate("", (value, peak), (value, 0), arrowprops={"arrowstyle": "-|>", "color": "C3", "lw": 3})
        top.text(value + 0.2, peak * 1.05, f"point mass P(X = {value}) = {p}")
else:
    k = np.array([v for v in jumps if v <= 12])
    p = np.array([jumps[v] for v in k])
    peak, inside = p.max(), (k > a) & (k <= b)
    top.bar(k[~inside], p[~inside], 0.7, color="0.85", label="other PMF bars")
    top.bar(k[inside], p[inside], 0.7, color="C0", label="bars in (a, b]")
    top.plot(k, [(data == v).mean() for v in k], "o", color="C1", label="sample frequency")
    top.set(ylabel="P(X = k)", ylim=(0, 1.3 * peak))
top.set_title(title)
top.legend(loc="upper right")

if SHOW_BAND:
    bottom.fill_between(x, np.maximum(cdf(x) - band, 0), np.minimum(cdf(x) + band, 1), color="C0", alpha=0.13, lw=0,
                        label="95% DKW band: ±1.36/√n")
bottom.plot(x, cdf(x), color="C0", lw=2.5, label="true CDF")
bottom.plot(x, ecdf(x), color="C1", lw=1.6, label="empirical CDF of the sample")
bottom.hlines([cdf(a), cdf(b)], -0.5, [a, b], color="0.4", ls=":", lw=1)
bottom.plot([b, b], [cdf(a), cdf(b)], color="C2", lw=5, solid_capstyle="butt", label="F(b) − F(a)")
bottom.set(xlabel="x", ylabel="F(x) = P(X ≤ x)", xlim=(-0.5, 12.5), ylim=(0, 1.05))
bottom.legend(loc="lower right" if a > 2 or not density else "center right")
for ax in (top, bottom):
    ax.axvline(a, color="0.4", ls="--", lw=1)
    ax.axvline(b, color="0.4", ls="--", lw=1)

interval = f"P({a:g} < X <= {b:g}) = F(b) - F(a)"
print(f"{interval:<34}{probability:.4f}")
print(f"{'share of the sample there':<34}{((data > a) & (data <= b)).mean():.4f}")
print(f"{f'P(X = {b:g})':<34}{jumps.get(b, 0):.4f}")
print(f"{'largest density value' if density else 'largest PMF bar':<34}{peak:.3f}")
print(f"{'largest gap between the CDFs':<34}{gap:.3f}   (95% DKW limit {band:.3f})")
plt.show()
