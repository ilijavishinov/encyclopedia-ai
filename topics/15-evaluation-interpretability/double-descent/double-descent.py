"""Double descent.

Fits 30 noisy points with more and more random ReLU features. The test error
explodes when the features are just enough to hit every point, then falls again.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P = 30            # number of features in the top plot, 1 to 400
N = 30            # training points, 10 to 60
NOISE = 0.2       # standard deviation of the noise in y, 0 to 0.6
RIDGE = 0.0       # penalty λ; 0 = smallest weights among the best fits. Try 1e-4, 1e-2
SEED = 15
FEATURE_DRAWS = 4  # the error curve averages this many random feature sets


def truth(x):
    return np.sin(2.5 * x) + 0.3 * x


def random_features(p, x_train, rng):
    """p functions max(0, ±(x - kink)). The kinks visit the gaps between the points in random order."""
    edges = np.r_[-1.1, x_train, 1.1]
    gap = np.resize(rng.permutation(N + 1), p)            # round-robin over the N + 1 gaps
    kink = edges[gap] + rng.uniform(0.15, 0.85, p) * (edges[gap + 1] - edges[gap])
    sign = rng.choice([-1, 1], p)
    return lambda x: np.maximum(0, sign * (x[:, None] - kink))


def fit(Phi, y):
    """Ridge / minimum-norm least squares, one singular direction of Phi at a time."""
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    keep = s > 1e-9 * s[0]                                # directions the data say nothing about get weight 0
    s = s[keep]
    return Vt[keep].T @ (s / (s**2 + RIDGE) * (U[:, keep].T @ y))   # about 1/s: huge if s is tiny


def errors(p, rng):
    features = random_features(p, x, rng)
    w = fit(features(x), y)
    miss = np.minimum((features(grid) @ w - truth(grid)) ** 2, 100)
    return miss.mean(), np.mean((features(x) @ w - y) ** 2), w, features


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
grid = np.linspace(-1, 1, 100)
x = -1 + 2 * (np.arange(N) + 0.5 + rng.uniform(-0.35, 0.35, N)) / N      # nearly even spacing
y = truth(x) + rng.normal(0, NOISE, N)
test, train, w, features = errors(P, np.random.default_rng([SEED, 0]))

sizes = np.unique(np.r_[np.round(10 ** np.linspace(0, 2.6, 46)), N - 1, N, N + 1]).astype(int)
curve = np.zeros((len(sizes), 2))                         # test and training error for every size
for draw in range(1, FEATURE_DRAWS + 1):
    for i, p in enumerate(sizes):                         # same seed, so the same order of gaps for every p
        curve[i] += np.array(errors(p, np.random.default_rng([SEED, draw]))[:2]) / FEATURE_DRAWS
best_small = np.argmin(np.where(sizes <= 2 * N / 3, curve[:, 0], np.inf))
peak = np.argmax(np.where(abs(sizes - N) <= 0.2 * N, curve[:, 0], 0))

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), layout="constrained")
top.plot(grid, truth(grid), "--", color="C2", label="truth")
top.plot(grid, features(grid) @ w, color="C0", lw=2.2, label=f"fit with p = {P} random ReLU features")
top.scatter(x, y, s=30, color="C1", edgecolor="white", zorder=3, label="training data")
top.set(title=f"one fit: p = {P}, n = {N}", xlabel="x", ylabel="y", xlim=(-1, 1), ylim=(-2.5, 2.5))
top.legend(loc="upper left", ncols=3, frameon=True, framealpha=0.9, edgecolor="none")

bottom.loglog(sizes, curve[:, 0], color="C0", lw=2.4, label=f"test MSE (mean of {FEATURE_DRAWS} draws)")
bottom.loglog(sizes, curve[:, 1] + 1e-6, color="C3", lw=1.8, label="training MSE")
bottom.axvline(N, color="0.5", ls="--", label="p = n")
bottom.axvline(P, color="C1", lw=1.5, label="current p")
bottom.set(title="error vs model size", xlabel="p (number of features)", ylabel="mean squared error",
           ylim=(1e-3, 1e2))
bottom.legend(loc="upper right")

print(f"n = {N}, noise sd {NOISE}, ridge {RIDGE}")
print(f"p = {P}: test MSE {test:.3f}, training MSE {train:.4f}, size of the weights {np.linalg.norm(w):.1f}")
print("averaged over feature draws        p    test MSE   training MSE")
for name, i in [("best small model", best_small), ("peak near p = n", peak), ("largest model", -1)]:
    print(f"  {name:<28}{sizes[i]:>6}{curve[i, 0]:>11.3f}{curve[i, 1]:>13.4f}")
plt.show()
