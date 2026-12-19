"""Linear regression by least squares.

Compares a line you choose with the least-squares line: residuals drawn as real
squares, and the bowl-shaped surface of the total squared error.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SLOPE = 0.2       # your line, -3 .. 3
INTERCEPT = 0.5   # your line, -4 .. 4
N = 12            # number of points
NOISE = 0.9       # standard deviation of the noise around the true line 0.7 x - 0.5
OUTLIER = 0.0     # moves the first point up by this much (the page lets you drag points)
SEED = 6

rng = np.random.default_rng(SEED)
x = rng.uniform(-4, 4, N)
y = 0.7 * x - 0.5 + rng.normal(0, NOISE, N)
y[0] += OUTLIER


def sse(w, b):
    """Sum of squared errors; w and b may be whole arrays of candidate lines."""
    w, b = np.asarray(w)[..., None], np.asarray(b)[..., None]
    return np.sum((y - w * x - b)**2, axis=-1)


# --- closed form for one feature: covariance / variance, through the point of means ---
dx, dy = x - x.mean(), y - y.mean()
w_ols = (dx @ dy) / (dx @ dx)
b_ols = y.mean() - w_ols * x.mean()

# the same answer from the normal equations, which work for any number of features
X = np.c_[x, np.ones(N)]
beta = np.linalg.solve(X.T @ X, X.T @ y)
assert np.allclose(beta, [w_ols, b_ols])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
residuals = y - (SLOPE * x + INTERCEPT)
for xi, yi, r in zip(x, y, residuals):     # each square has the residual as its side
    corner = xi - max(r, 0), yi - max(r, 0)
    left.add_patch(plt.Rectangle(corner, abs(r), abs(r), color="C1", alpha=0.18, lw=0))
left.vlines(x, y - residuals, y, color="C1", lw=1.5, label="residuals of your line (and their squares)")
ends = np.array([-5, 5])
left.plot(ends, SLOPE * ends + INTERCEPT, color="C0", lw=2.5, label="your line")
left.plot(ends, w_ols * ends + b_ols, "k--", lw=1.8, label="least squares")
left.plot(x.mean(), y.mean(), "kx", ms=8, mew=2, label="point of means")
left.scatter(x, y, color="C0", edgecolor="white", s=50, zorder=3)
left.set(title="total orange area = sum of squared errors", xlabel="x", ylabel="y", xlim=(-5, 5),
         ylim=(min(-5, y.min() - 0.5), max(5, y.max() + 0.5)), aspect="equal")
left.legend(loc="upper left", frameon=True, framealpha=0.85)

W, B = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(-4, 4, 241))
best = sse(w_ols, b_ols)
height = np.log1p((sse(W, B) - best) / max(1, best))      # log scale, or only the steep walls would show
right.imshow(height, origin="lower", extent=[-3, 3, -4, 4], aspect="auto", cmap="Blues_r", vmax=4)
right.contour(W, B, height, levels=8, colors="white", linewidths=0.7, alpha=0.7)
right.plot(w_ols, b_ols, "x", color="C1", ms=10, mew=2.5, label="least squares")
right.plot(SLOPE, INTERCEPT, "o", mfc="none", mec="k", ms=10, mew=2, label="your line")
right.grid(False)
right.set(title="error of every possible line (dark = small)", xlabel="slope w", ylabel="intercept b")
right.legend(loc="upper right", frameon=True)

total = dy @ dy                            # squared error of always predicting the mean
for name, w, b in [("your line", SLOPE, INTERCEPT), ("least squares", w_ols, b_ols)]:
    print(f"{name:<16}y = {w:.2f} x {b:+.2f}   SSE {sse(w, b):.2f}   R² {1 - sse(w, b) / total:.3f}")
print(f"correlation²    {np.corrcoef(x, y)[0, 1]**2:.3f} (equals R² when there is one feature)")
plt.show()
