"""Heteroscedasticity & robust standard errors.

Simulates noise that is louder in some places than in others and checks how often
the 95% intervals of five standard-error formulas contain the true slope.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "ends"      # where the noise is loud: ends, fan, middle, flat
STRENGTH = 1.0      # 0 = equal noise, 1 = very unequal
N = 40
SHOWN = "classic"   # formula used for the drawn intervals: classic, HC0, HC1, HC2, HC3
SKEWED_X = False    # a few high-leverage points
STUDIES = 4000
SEED = 2
TRUE_SLOPE = 1.0

u = (np.arange(N) + 0.5) / N
x = np.minimum(10, 0.6 * np.exp(0.9 * norm.ppf(u))) if SKEWED_X else 10 * u


def sigma(x):
    """Standard deviation of the noise at x."""
    c = x / 10 - 0.5
    loud = {"ends": 0.15 + 5.72 * abs(c)**1.5, "fan": 0.1 + 1.9 * x / 10,
            "middle": 0.1 + 2.4 * np.maximum(0, 1 - 2.6 * abs(c)), "flat": np.ones_like(c)}[SHAPE]
    return 2.5 * (1 - STRENGTH + STRENGTH * loud)


def standard_errors(e, d, h):
    """Five formulas for the standard error of the slope. e: one row of residuals per study."""
    sxx = d @ d
    meat = d**2 * e**2                      # every point brings its own squared residual
    return {
        "classic": np.sqrt((e**2).sum(1) / (N - 2) / sxx),
        "HC0": np.sqrt(meat.sum(1)) / sxx,
        "HC1": np.sqrt(meat.sum(1) * N / (N - 2)) / sxx,
        "HC2": np.sqrt((meat / (1 - h)).sum(1)) / sxx,
        "HC3": np.sqrt((meat / (1 - h)**2).sum(1)) / sxx,
    }


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
d = x - x.mean()
h = 1 / N + d**2 / (d @ d)                  # leverage
Y = 2 + TRUE_SLOPE * x + sigma(x) * rng.normal(size=(STUDIES, N))
slopes = Y @ d / (d @ d)
residuals = Y - Y.mean(1, keepdims=True) - slopes[:, None] * d
se = standard_errors(residuals, d, h)
true_se = np.sqrt((d**2 * sigma(x)**2).sum()) / (d @ d)      # exact, because we know the noise
t_crit = t_dist.ppf(0.975, N - 2)
coverage = {name: np.mean(abs(slopes - TRUE_SLOPE) <= t_crit * s) for name, s in se.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["studies", "coverage"]], figsize=(9, 7.5),
                             layout="constrained")
g = np.linspace(0, 10, 200)
ax["data"].fill_between(g, 2 + g - 2 * sigma(g), 2 + g + 2 * sigma(g), color="C3", alpha=0.2,
                        label="±2σ(x), where the noise lives")
ax["data"].plot(x, Y[0], "o", color="0.4", ms=4, label="one study")
ax["data"].plot(g, 2 + g, "--", color="C2", label="true line")
ax["data"].plot(g, Y[0].mean() + slopes[0] * (g - x.mean()), color="C0", lw=2.5, label="least-squares fit")
ax["data"].set(xlabel="x", ylabel="y")
ax["data"].legend(loc="upper left")

for i in range(40):
    half = t_crit * se[SHOWN][i]
    hit = abs(slopes[i] - TRUE_SLOPE) <= half
    color, width = ("C0", 1.5) if hit else ("C7", 2.5)
    ax["studies"].plot([slopes[i] - half, slopes[i] + half], [i, i], color=color, lw=width)
ax["studies"].axvline(TRUE_SLOPE, color="C2", ls="--")
ax["studies"].set(title=f"95% intervals of 40 studies ({SHOWN})", xlabel="slope", yticks=[])

bars = ax["coverage"].bar(list(coverage), list(coverage.values()),
                          color=["C0" if name == SHOWN else "0.8" for name in coverage])
ax["coverage"].bar_label(bars, fmt="{:.0%}", label_type="center")
ax["coverage"].axhline(0.95, color="k", ls="--")
ax["coverage"].set(title=f"share of {STUDIES} intervals that contain the truth",
                   ylim=(min(0.8, *coverage.values()) - 0.03, 1))

print(f"true standard error of the slope: {true_se:.3f}")
print("formula   average SE   coverage of the 95% interval")
for name in se:
    print(f"{name:<8} {se[name].mean():10.3f} {coverage[name]:12.1%}")
plt.show()
