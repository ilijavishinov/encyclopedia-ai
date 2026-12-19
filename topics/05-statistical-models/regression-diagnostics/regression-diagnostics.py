"""Regression diagnostics: leverage, outliers & influence.

Fits a line once and computes, without any refitting, how surprising each point
is and how far the line would move if that point were deleted.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as t_dist

# --- knobs (same as on the page) ---------------------------------------
SCENARIO = "bad leverage"  # bad leverage, good leverage, middle outlier, masking, clean
NOISE = 1.0                # noise of the ordinary points
DELETE = []                # indices of points to delete first, e.g. [-1] in the masking scenario
SEED = 21

EXTRA = {"bad leverage": [(14, 5)], "good leverage": [(14, 14.2)], "middle outlier": [(4.1, 13)],
         "masking": [(13.6, 4.6), (14.2, 4.4)], "clean": []}


def make_data():
    rng = np.random.default_rng(SEED)
    x = 1 + np.linspace(0, 6, 20) + rng.normal(0, 0.25, 20)
    y = 3 + 0.8 * x + rng.normal(0, NOISE, 20)
    points = np.vstack([np.c_[x, y], np.reshape(EXTRA[SCENARIO], (-1, 2))])
    return np.delete(points, DELETE, axis=0).T


def diagnose(x, y):
    X = np.column_stack([np.ones_like(x), x])
    n, p = X.shape
    inverse = np.linalg.inv(X.T @ X)
    beta = inverse @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, inverse, X)              # leverage: diagonal of the hat matrix
    s2 = e @ e / (n - p)
    s2_without = (e @ e - e**2 / (1 - h)) / (n - p - 1)      # noise variance with point i left out
    t = e / np.sqrt(s2_without * (1 - h))                    # externally studentized residual
    cook = e**2 / (p * s2) * h / (1 - h)**2
    shift = (X @ inverse) * (e / (1 - h))[:, None]           # change of the coefficients if i is deleted
    dfbetas = shift[:, 1] / np.sqrt(s2_without * inverse[1, 1])
    return beta, h, t, cook, shift, dfbetas


# --- compute ------------------------------------------------------------
x, y = make_data()
n, p = len(x), 2
beta, h, t, cook, shift, dfbetas = diagnose(x, y)
i = cook.argmax() if SCENARIO == "clean" else n - 1          # the point we look at
without = beta - shift[i]                                    # coefficients without it, no refit needed
refit = np.polyfit(np.delete(x, i), np.delete(y, i), 1)[::-1]
assert np.allclose(without, refit)                           # the shortcut is exact
p_value = min(1, n * 2 * t_dist.sf(abs(t[i]), n - p - 1))    # Bonferroni: we picked the worst of n points

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["influence", "dfbetas"]], figsize=(9, 8),
                             height_ratios=[1.2, 1], layout="constrained")
color = np.where(cook > 1, "C7", np.where(cook > 4 / n, "C3", "C0"))
g = np.array([0, 16])
ax["fit"].plot(g, beta[0] + beta[1] * g, "k", lw=2.5, label=f"all points, slope {beta[1]:.2f}")
ax["fit"].plot(g, without[0] + without[1] * g, "--", color="C2", lw=2.2,
               label=f"without the circled point, {without[1]:.2f}")
ax["fit"].scatter(x, y, c=color, zorder=3)
ax["fit"].plot(x[i], y[i], "o", ms=15, mfc="none", mec="k")
ax["fit"].set(title=SCENARIO, xlabel="x", ylabel="y")
ax["fit"].legend()

grid = np.linspace(0.01, min(0.98, max(0.35, h.max()) + 0.1), 300)
edge = 1.15 * max(4, abs(t).max())
for level, c in [(0.5, "C3"), (1, "C7")]:                    # contours of Cook's distance
    r2 = level * p * (1 - grid) / grid                       # needed squared standardized residual
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = np.where(r2 < n - p, np.sqrt(r2 * (n - p - 1) / (n - p - r2)), np.nan)
    ax["influence"].plot(grid, bound, color=c, label=f"Cook's D = {level}")
    ax["influence"].plot(grid, -bound, color=c)
ax["influence"].scatter(h, t, c=color, zorder=3)
ax["influence"].axvline(2 * p / n, color="0.5", ls=":")
for v in (-3, 3):
    ax["influence"].axhline(v, color="0.5", ls=":")
ax["influence"].set(title="influence plot", xlabel="leverage", ylabel="studentized residual",
                    ylim=(-edge, edge))
ax["influence"].legend()

ax["dfbetas"].bar(np.arange(1, n + 1), dfbetas, color=color)
for v in (-2, 2):
    ax["dfbetas"].axhline(v / np.sqrt(n), color="0.5", ls=":")
ax["dfbetas"].set(title="shift of the slope in standard errors", xlabel="deleted point", ylabel="DFBETAS")

print(f"circled point: leverage {h[i]:.2f} (average {p / n:.2f}), studentized residual {t[i]:.2f}, "
      f"Bonferroni p = {p_value:.3f}")
print(f"               Cook's distance {cook[i]:.2f}, DFBETAS {dfbetas[i]:.2f}")
print(f"slope with it {beta[1]:.2f}, without it {without[1]:.2f}")
print(f"points with Cook's distance above 4/n: {(cook > 4 / n).sum()}")
plt.show()
