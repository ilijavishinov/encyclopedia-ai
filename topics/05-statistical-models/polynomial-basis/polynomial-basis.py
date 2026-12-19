"""Polynomial regression & basis functions.

Bends a linear model into a curve by feeding it transformed copies of x, shows the
weighted building blocks, and the ripple that moving one data point causes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BASIS = "powers"   # powers, legendre, bumps, hinges, steps, waves
M = 8              # number of basis functions
TRUTH = "runge"    # runge, sine, step
NOISE = 0.05
RIDGE = 0.0        # ridge penalty
MOVED = 10         # index of the data point that is nudged in the bottom plot
N = 20
SEED = 3

TRUTHS = {
    "runge": lambda x: 1 / (1 + 25 * x**2),
    "sine": lambda x: 0.5 + 0.45 * np.sin(5 * x),
    "step": lambda x: 1 / (1 + np.exp(-14 * (x - 0.1))),
}


def basis(x):
    """Design matrix: one row per x, one column per basis function."""
    one = np.ones_like(x)
    if BASIS == "powers":
        return np.vander(x, M, increasing=True)
    if BASIS == "legendre":                         # spans the same curves as the powers
        return np.polynomial.legendre.legvander(x, M - 1)
    if BASIS == "bumps":
        centers = np.linspace(-1, 1, M - 1) if M > 2 else np.zeros(M - 1)
        width = 0.8 * (2 / (M - 2) if M > 2 else 0.6)
        return np.column_stack([one] + [np.exp(-(x - c)**2 / (2 * width**2)) for c in centers])
    if BASIS == "hinges":
        knots = np.linspace(-1, 1, M)[1:-1]
        return np.column_stack([one, x] + [np.maximum(0, x - c) for c in knots])[:, :M]
    if BASIS == "steps":                            # the outer bins extend beyond the data
        which = np.clip(np.floor((x + 1) / 2 * M), 0, M - 1)
        return (which[:, None] == np.arange(M)).astype(float)
    waves = [f(k * np.pi * x / 1.2) for k in range(1, M) for f in (np.sin, np.cos)]
    return np.column_stack([one] + waves)[:, :M]


def fit(Phi, y):
    """Least squares; a ridge penalty is the same as M extra rows sqrt(ridge) * identity."""
    rows = np.vstack([Phi, np.sqrt(RIDGE) * np.eye(M)]) if RIDGE else Phi
    target = np.r_[y, np.zeros(len(rows) - len(y))]
    Q, R = np.linalg.qr(rows)
    return np.linalg.solve(R, Q.T @ target), np.linalg.cond(rows)


# --- compute ------------------------------------------------------------
truth = TRUTHS[TRUTH]
x = np.linspace(-1, 1, N)
y = truth(x) + np.random.default_rng(SEED).normal(0, NOISE, N)
weights, condition = fit(basis(x), y)

g = np.linspace(-1.25, 1.25, 501)                   # a little beyond the data on both sides
blocks = basis(g) * weights
curve = blocks.sum(1)
ripple = basis(g) @ fit(basis(x), np.eye(N)[MOVED])[0]   # response of the curve to y[MOVED] + 1

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(9, 9), height_ratios=[1.4, 1, 0.8], sharex=True, layout="constrained")
axes[0].plot(g, truth(g), "--", color="C2", label="true curve")
axes[0].plot(g, curve, color="C1", lw=3, label="fitted curve")
axes[0].plot(x, y, "o", color="C0", label="data")
axes[0].plot(x[MOVED], y[MOVED], "o", ms=13, mfc="none", mec="k")
axes[0].set(title=f"{M} basis functions: {BASIS}", ylabel="y", ylim=(-0.6, 1.6))
axes[0].legend()

axes[1].plot(g, blocks, lw=1.3)
axes[1].plot(g, curve, color="k", lw=2.5, label="their sum = the fitted curve")
top = 1.1 * abs(blocks[abs(g) <= 1]).max()
axes[1].set(title="each basis function times its weight", ylabel="contribution", ylim=(-top, top))
axes[1].legend()

axes[2].plot(g, ripple, color="C6")
axes[2].axvline(x[MOVED], color="0.5", ls="--")
axes[2].set(title="change in the curve when the circled point moves up by 1", xlabel="x", ylim=(-0.6, 1.1))
for ax in axes:
    for left, right in [(-1.25, -1), (1, 1.25)]:
        ax.axvspan(left, right, color="0.5", alpha=0.12)   # no data here

inside = np.linspace(-1, 1, 401)
far = abs(inside - x[MOVED]) > 0.4
ripple_inside = basis(inside) @ fit(basis(x), np.eye(N)[MOVED])[0]
print(f"misfit at the points       {np.sqrt(np.mean((y - basis(x) @ weights)**2)):.3f}")
print(f"error vs the true curve    {np.sqrt(np.mean((truth(inside) - basis(inside) @ weights)**2)):.3f}")
print(f"largest |weight|           {abs(weights).max():.1f}")
print(f"condition number           {condition:.1f}")
print(f"prediction at x = 1.25     {curve[-1]:.2f}")
print(f"largest ripple beyond 0.4  {abs(ripple_inside[far]).max():.3f}")
plt.show()
