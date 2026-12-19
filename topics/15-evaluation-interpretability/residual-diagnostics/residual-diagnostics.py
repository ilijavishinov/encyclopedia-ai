"""Residual diagnostics: residual plots, Q-Q, leverage & Cook's distance.

Fits a straight line to data that break one of its assumptions, then draws the
four classic residual plots and tests for uneven noise (Breusch-Pagan).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm

# --- knobs (same as on the page) ---------------------------------------
SCENARIO = "curvature"  # well specified, curvature, heteroscedastic, heavy tails, high-leverage outlier
SEVERITY = 1.0          # 0 (no problem) .. 1
N = 80                  # 20 .. 300
SEED = 66


def true_mean(x):
    bend = 0.15 * SEVERITY * (x - 5) ** 2 if SCENARIO == "curvature" else 0
    return 1 + 0.5 * x + bend


def simulate(rng):
    x = rng.uniform(0, 10, N)
    noise = rng.normal(size=N)
    if SCENARIO == "heteroscedastic":          # the noise level grows with x
        noise *= 0.25 + 0.35 * SEVERITY * x
    elif SCENARIO == "heavy tails":            # Student-t: 30 degrees of freedom (mild) down to 2 (wild)
        noise = rng.standard_t(30 - 28 * SEVERITY, N)
    y = true_mean(x) + noise
    if SCENARIO == "high-leverage outlier":    # move one point far to the right and far below the line
        x[0] = 10 + 10 * SEVERITY
        y[0] = 1 + 0.5 * x[0] - 12 * SEVERITY
    return x, y


def fit_line(x, y):
    """Least squares with an intercept: (intercept, slope)."""
    d = x - x.mean()
    slope = d @ (y - y.mean()) / (d @ d)
    return y.mean() - slope * x.mean(), slope


def smooth(x, y, grid):
    """Moving average with Gaussian weights: the trend line of the residual plots."""
    width = 0.12 * np.ptp(grid)
    w = np.exp(-0.5 * ((grid[:, None] - x) / width) ** 2)
    return w @ y / w.sum(1)


# --- compute ------------------------------------------------------------
x, y = simulate(np.random.default_rng(SEED))
intercept, slope = fit_line(x, y)
fitted = intercept + slope * x
e = y - fitted
p = 2                                                        # number of coefficients
sigma = np.sqrt(e @ e / (N - p))
h = 1 / N + (x - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)  # leverage: the pull each point has on the line
r = e / (sigma * np.sqrt(1 - h))                             # standardized residuals
cook = r**2 / p * h / (1 - h)

# Breusch-Pagan (Koenker's version): can x explain the squared residuals?
e2 = e**2
a0, a1 = fit_line(x, e2)
r2_aux = 1 - np.sum((e2 - a0 - a1 * x) ** 2) / np.sum((e2 - e2.mean()) ** 2)
bp_p = chi2.sf(N * r2_aux, df=1)
kurtosis = np.mean(e**4) / np.mean(e**2) ** 2 - 3
r2 = 1 - e @ e / np.sum((y - y.mean()) ** 2)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["fitted", "qq"], ["scale", "leverage"]],
                             figsize=(9, 9), layout="constrained")
colors = np.where(cook > 0.5, "C7", "C0")
line = np.linspace(x.min(), x.max(), 200)
ax["data"].scatter(x, y, s=16, c=colors, label="data (red: Cook's D > 0.5)")
ax["data"].plot(line, true_mean(line), "--", color="0.5", label="true mean")
ax["data"].plot(line, intercept + slope * line, color="C1", lw=2.2, label="least-squares fit")
ax["data"].set(title=f"{SCENARIO}, severity {SEVERITY}", xlabel="x", ylabel="y")
ax["data"].legend()

pad = 0.08 * np.ptp(fitted)
grid = np.linspace(fitted.min() - pad, fitted.max() + pad, 60)
root = np.sqrt(abs(r))
for key, values, level, title, ylabel in [
        ("fitted", e, 0, "residuals vs fitted: look for a curve", "residual"),
        ("scale", root, 0.822, "scale-location: look for a slope", "√|std. residual|")]:   # 0.822 = E√|Z|
    ax[key].axhline(level, ls="--", color="0.5", lw=1)
    ax[key].scatter(fitted, values, s=12, c=colors)
    ax[key].plot(grid, smooth(fitted, values, grid), color="C1", lw=2.2, label="smoothed trend")
    ax[key].set(title=title, xlabel="fitted value", ylabel=ylabel)
    ax[key].legend()
ax["scale"].set_ylim(0, 1.05 * max(2, root.max()))

order = np.argsort(r)                          # smallest residual against smallest normal quantile, and so on
quantiles = norm.ppf((np.arange(1, N + 1) - 0.375) / (N + 0.25))
ax["qq"].axline((0, 0), slope=1, ls="--", color="0.5", lw=1)
ax["qq"].scatter(quantiles, r[order], s=12, c=colors[order])
ax["qq"].set(title="normal Q-Q: look for bent ends", xlabel="normal quantile", ylabel="std. residual")

hh = np.linspace(0.004, 1.1 * h.max(), 300)
for d, style in [(0.5, "--"), (1, "-")]:       # points with the same Cook's distance d
    contour = np.sqrt(p * d * (1 - hh) / hh)
    ax["leverage"].plot(hh, contour, style, color="C7", lw=1.2, label=f"Cook's distance {d}")
    ax["leverage"].plot(hh, -contour, style, color="C7", lw=1.2)
ax["leverage"].axhline(0, ls="--", color="0.5", lw=1)
ax["leverage"].scatter(h, r, s=12, c=colors)
edge = 1.1 * max(3, abs(r).max(), np.sqrt(p * 0.5 * (1 - h.max()) / h.max()))   # keep a contour in view
ax["leverage"].set(title="residuals vs leverage: look beyond the red lines", xlabel="leverage h",
                   ylabel="std. residual", xlim=(0, hh[-1]), ylim=(-edge, edge))
ax["leverage"].legend()

print(f"fitted slope         {slope:.3f}   (true 0.5)")
print(f"R²                   {r2:.3f}")
print(f"Breusch-Pagan p      {bp_p:.2g}")
print(f"excess kurtosis      {kurtosis:.2f}")
print(f"max Cook's distance  {cook.max():.2f}")
print(f"|std. residual| > 3  {(abs(r) > 3).sum()} of {N} points")
plt.show()
