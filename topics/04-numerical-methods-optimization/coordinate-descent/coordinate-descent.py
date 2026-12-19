"""Coordinate descent: one variable at a time.

Minimises a function of two variables by moving along one axis at a time, each
move exact, and compares the staircase with gradient descent on the same budget.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SURFACE = "quadratic"  # quadratic, lasso, trap
RHO = 0.9              # correlation between x1 and x2, -0.95 .. 0.99
ORDER = "cyclic"       # cyclic, random, greedy
START = (-2.4, 2.2)
BUDGET = 200           # coordinate updates; one full gradient step costs 2 of them
SEED = 9               # only used by ORDER = "random"

# quadratic and lasso are both  1/2 (x-c)' Q (x-c) + LAM * (|x1| + |x2|);  the quadratic has LAM = 0
Q = np.array([[1, RHO], [RHO, 1]])
C, LAM = {"quadratic": (np.array([1, -0.5]), 0.0),
          "lasso": (np.array([1.3, -0.15]), 0.35),
          "trap": (np.zeros(2), 0.0)}[SURFACE]
LIPSCHITZ = 1 + abs(RHO)   # largest eigenvalue of Q


def soft(v, t):
    """Soft-threshold: the exact minimiser of 1/2 (z-v)^2 + t|z|."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0)


def f(x):
    a, b = x
    if SURFACE == "trap":    # |x1 - x2| couples the variables and is not smooth
        return np.abs(a - b) + 0.1 * (a**2 + b**2)
    u, v = a - C[0], b - C[1]
    return 0.5 * (u**2 + v**2) + RHO * u * v + LAM * (np.abs(a) + np.abs(b))


def best_along(x, i):
    """Exact minimiser of f along coordinate i, the other one frozen."""
    other = 1 - i
    if SURFACE == "trap":    # the kink at x_i = x_other wins as long as |x_other| <= 5
        z = np.clip(x[other], -5, 5)
    else:
        z = soft(C[i] - RHO * (x[other] - C[other]), LAM)
    new = x.copy()
    new[i] = z
    return new


def coordinate_descent(x, rng):
    path = [x]
    for k in range(BUDGET):
        if ORDER == "greedy":     # try both moves, keep the one that lowers f most
            x = min(best_along(x, 0), best_along(x, 1), key=f)
        else:
            x = best_along(x, k % 2 if ORDER == "cyclic" else rng.integers(2))
        path.append(x)
    return np.array(path)


def gradient_method(x, steps):
    """Moves both variables at once: proximal gradient, or subgradient steps on the trap."""
    path = [x]
    for k in range(steps):
        if SURFACE == "trap":
            s = np.sign(x[0] - x[1])
            g = np.array([s, -s]) + 0.2 * x
            x = x - 0.3 / np.sqrt(k + 1) * g / (np.linalg.norm(g) or 1)
        else:                # gradient step, then the soft-threshold (which does nothing if LAM = 0)
            x = soft(x - Q @ (x - C) / LIPSCHITZ, LAM / LIPSCHITZ)
        path.append(x)
    return np.array(path)


# --- compute ------------------------------------------------------------
start = np.array(START, float)
cd = coordinate_descent(start, np.random.default_rng(SEED))
gd = gradient_method(start, BUDGET // 2)
if SURFACE == "lasso":       # no formula for the minimum: run proximal gradient for very long
    f_star = min(f(gradient_method(np.zeros(2), 20000)[-1]), f(cd.T).min(), f(gd.T).min())
else:
    f_star = f(C)
gap_cd, gap_gd = f(cd.T) - f_star, f(gd.T) - f_star

# --- draw ---------------------------------------------------------------
baseline = {"quadratic": "gradient descent (step 1/L)", "lasso": "proximal gradient (step 1/L)",
            "trap": "subgradient method (step 0.3/√k)"}[SURFACE]
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.15, 1], layout="constrained")
gx, gy = np.meshgrid(np.linspace(-3, 3, 301), np.linspace(-2.6, 2.6, 261))
left.contour(gx, gy, np.log(f((gx, gy)) - f_star + 1e-4), levels=np.linspace(-6, 2.5, 13),
             colors="0.75", linewidths=0.9)
if SURFACE == "trap":
    left.plot([-3, 3], [-3, 3], "--", color="C7", lw=1.2, label="diagonal: no single coordinate can improve")
left.plot(*gd.T, color="C6", lw=1.6, label=baseline)
left.plot(*cd.T, "o-", color="C0", ms=3, lw=2, label="coordinate descent")
left.plot(*start, "o", color="0.4", label="start")
if SURFACE != "lasso":
    left.plot(*C, "kx", ms=8, mew=2, label="true minimum")
left.set(title=f"{SURFACE}, ρ = {RHO}, {ORDER} order", xlabel="x₁", ylabel="x₂",
         xlim=(-3, 3), ylim=(-2.6, 2.6), aspect="equal")
left.legend(loc="lower left", frameon=True, framealpha=0.9)
for updates, gap, color, name in [(np.arange(BUDGET + 1), gap_cd, "C0", "coordinate descent"),
                                  (2 * np.arange(len(gd)), gap_gd, "C6", baseline)]:
    right.plot(updates, np.log10(np.maximum(gap, 1e-12)), color=color, lw=2, label=name)
right.set(title="distance to the minimum value", xlabel="coordinate updates (one full gradient step = 2)",
          ylabel="log₁₀ (f − f*)", ylim=(-12.3, 1.5), xlim=(0, BUDGET))
right.legend(loc="upper right")


def updates_to(gap, cost, tol=1e-8):
    below = np.flatnonzero(gap < tol)
    return below[0] * cost if len(below) else f"more than {BUDGET}"


x1, x2 = cd[-1]
print(f"{'coordinate descent ends at':<36}({x1:.3f}, {x2:.3f}), f − f* = {max(gap_cd[-1], 0):.3g}")
print(f"{'updates until f − f* < 1e-8':<36}{updates_to(gap_cd, 1)}")
print(f"{'same for ' + baseline.split(' (')[0]:<36}{updates_to(gap_gd, 2)}, ends at {max(gap_gd[-1], 0):.2g}")
if SURFACE == "quadratic" and ORDER == "cyclic":
    error = np.linalg.norm(cd - C, axis=1)       # one sweep = two updates
    if error[6] > 1e-13:
        print(f"{'error ratio per sweep (theory ρ²)':<36}{error[8] / error[6]:.3f} ({RHO**2:.3f})")
plt.show()
