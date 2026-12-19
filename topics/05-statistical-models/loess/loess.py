"""LOESS: locally weighted regression.

Fits a small weighted line around every target point, optionally down-weights
outliers, and shows the window and the local line at one target x0.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPAN = 0.3      # fraction of the data in each window, 0.08 .. 1
DEGREE = 1      # local polynomial: 0 = weighted average, 1 = line, 2 = parabola
TARGET = 4.0    # the point x0 that is shown in detail, 0 .. 10
OUTLIERS = 5    # 0 .. 15
ROBUST = True   # three rounds of down-weighting points with large residuals
N = 100
SEED = 0

rng = np.random.default_rng(SEED)
x = np.sort(rng.uniform(0, 10, N))
y = np.sin(0.9 * x) + 0.1 * x + rng.normal(0, 0.25, N)
hit = rng.integers(N, size=OUTLIERS)
np.add.at(y, hit, rng.choice([-1, 1], OUTLIERS) * rng.uniform(2, 3.5, OUTLIERS))


def local_fit(x0, robustness):
    """Weighted polynomial fit centred at x0. Returns its coefficients, the weights and the half-width h."""
    distance = abs(x - x0)
    neighbours = max(3, int(np.ceil(SPAN * N)))
    h = np.sort(distance)[neighbours - 1] * 1.0001 + 1e-9       # reach just past the last neighbour
    w = np.clip(1 - (distance / h)**3, 0, None)**3 * robustness  # tricube kernel
    powers = (x - x0)[:, None] ** np.arange(DEGREE + 1)
    A = powers.T * w @ powers + 1e-9 * np.eye(DEGREE + 1)
    return np.linalg.solve(A, powers.T * w @ y), w, h


def smooth(at, robustness):
    """The curve: at every position, the height of the local fit at its own centre."""
    return np.array([local_fit(x0, robustness)[0][0] for x0 in at])


def robustness_weights(rounds):
    weights = np.ones(N)
    for _ in range(rounds):
        residual = y - smooth(x, weights)
        u = residual / (6 * np.median(abs(residual)))
        weights = np.clip(1 - u**2, 0, None)**2                 # bisquare: 0 beyond 6 median residuals
    return weights


# --- compute ------------------------------------------------------------
plain = np.ones(N)
robustness = robustness_weights(3 if ROBUST else 0)
coef, w, h = local_fit(TARGET, robustness)
g = np.linspace(0, 10, 200)
truth = np.sin(0.9 * g) + 0.1 * g
curve, plain_curve = smooth(g, robustness), smooth(g, plain)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
ax.axvspan(TARGET - h, TARGET + h, color="C3", alpha=0.1, label=f"window around x₀ = {TARGET:g}")
flagged = robustness < 0.05
ax.scatter(x, y, s=8 + 90 * w, color=np.where(flagged, "C7", "C0"), alpha=np.where(w > 0, 0.9, 0.45), lw=0)
ax.scatter([], [], s=40, color="C0", label="data (size = weight at x₀)")
ax.scatter([], [], s=20, color="C7", label="down-weighted to about 0")
ax.plot(g, truth, ":", color="0.4", lw=1.5, label="true function")
if ROBUST:
    ax.plot(g, plain_curve, "--", color="C1", lw=1.3, label="LOESS without the robust step")
ax.plot(g, curve, color="C1", lw=3, label="LOESS curve")
local = np.linspace(TARGET - h, TARGET + h, 50)
local_curve = (local - TARGET)[:, None] ** np.arange(DEGREE + 1) @ coef
ax.plot(local, local_curve, color="C3", lw=2.5, ls="--", label="local fit at x₀")
ax.plot(TARGET, coef[0], "o", color="C3", ms=10, mec="white")
ax.set(title=f"span {SPAN:g}, local degree {DEGREE}", xlabel="x", ylabel="y", xlim=(0, 10),
       ylim=(min(-3.5, y.min() - 0.3), 1.35 * max(4, y.max())))
ax.legend(loc="upper center", ncols=3)

print(f"height at x₀ = {TARGET:g}         {coef[0]:.3f} (true {np.sin(0.9 * TARGET) + 0.1 * TARGET:.3f})")
print(f"window half-width h       {h:.2f}")
print(f"points in the window      {np.sum(w > 0)}")
print(f"points with weight ≈ 0    {flagged.sum()}")
error, plain_error = [np.sqrt(np.mean((c - truth)**2)) for c in (curve, plain_curve)]
print(f"typical error of the curve {error:.3f}" + (f" (without the robust step {plain_error:.3f})" if ROBUST else ""))
plt.show()
