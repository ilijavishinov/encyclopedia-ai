"""Quantile regression with the pinball loss.

Fits lines with a chosen fraction of the points below them, by iteratively
reweighted least squares, and compares them with the ordinary mean line.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TAU = 0.75      # quantile level of the highlighted line, 0.02 .. 0.98
SPREAD = 0.6    # heteroscedasticity: how much the noise grows with x, 0 .. 1
OUTLIERS = 0    # points lifted by 12 to 18, 0 .. 20
N = 200
SEED = 3

rng = np.random.default_rng(SEED)
x = rng.uniform(0, 10, N)
y = 1 + 0.5 * x + rng.normal(0, 0.4 + SPREAD * 0.35 * x)
np.add.at(y, rng.integers(N, size=OUTLIERS), rng.uniform(12, 18, OUTLIERS))
X = np.c_[np.ones(N), x]


def pinball(r, tau):
    """Tilted V: tau per unit above the line, 1 - tau per unit below."""
    return r * (tau - (r < 0))


def quantile_line(tau, steps=80):
    """Minimise the total pinball loss. |r| = r² / |r|, so it is a weighted square with weight
    (tau or 1 - tau) / |r|: solve weighted least squares, update the weights, repeat."""
    beta = np.array([y.mean(), 0.0])
    for _ in range(steps):
        r = y - X @ beta
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(abs(r), 1e-4)
        beta = np.linalg.solve(X.T * w @ X, X.T * w @ y)
    return beta


# --- compute ------------------------------------------------------------
chosen = quantile_line(TAU)
fan = {tau: quantile_line(tau) for tau in (0.1, 0.5, 0.9)}
ols = np.linalg.lstsq(X, y, rcond=None)[0]
below = y < X @ chosen

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=[1.7, 1], layout="constrained")
ends = np.array([0, 10])
left.scatter(x[below], y[below], s=12, color="C0", alpha=0.7, label=f"points below the τ = {TAU:g} line")
left.scatter(x[~below], y[~below], s=12, color="0.7")
for tau, (b0, b1) in fan.items():
    left.plot(ends, b0 + b1 * ends, color="C2", lw=2.4 if tau == 0.5 else 1.6, ls="-" if tau == 0.5 else "--")
    left.text(10.1, b0 + b1 * 10, f"τ = {tau}", color="C2", va="center", fontsize=9)
left.plot([], [], color="C2", label="τ = 0.1, 0.5, 0.9")
left.plot(ends, ols[0] + ols[1] * ends, color="C1", lw=2, label="ordinary least squares (mean)")
left.plot(ends, chosen[0] + chosen[1] * ends, color="C0", lw=3, label=f"τ = {TAU:g}")
left.set(title="a fan of quantile lines", xlabel="x", ylabel="y", xlim=(0, 11.3))
left.legend(loc="upper left")

r = np.linspace(-3, 3, 301)
right.plot(r, pinball(r, TAU), color="C0", lw=2.6, label=f"τ = {TAU:g}: {TAU:g} per unit above, {1 - TAU:.2f} below")
right.plot(r, pinball(r, 0.5), "--", color="0.6", label="τ = 0.5: half the absolute error")
right.set(title="pinball loss of one residual", xlabel="residual r = y − line", ylabel="loss", ylim=(0, 3.4))
right.legend(loc="upper center")

print(f"{'line':<12}{'intercept':<12}{'slope':<9}points below")
lines = {f"τ = {TAU:g}": chosen, **{f"τ = {t:g}": b for t, b in fan.items()}, "OLS": ols}
for name, (b0, b1) in lines.items():
    print(f"{name:<12}{b0:<12.3f}{b1:<9.3f}{np.mean(y < b0 + b1 * x):.1%}")
plt.show()
