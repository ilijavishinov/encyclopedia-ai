"""Kernel PCA.

Runs PCA in an invisible feature space using only pairwise similarities, so
it can pull apart groups that no straight direction separates.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "circles"   # circles, moons, blobs
KERNEL = "rbf"        # rbf, poly (degree 2), linear (= ordinary PCA)
LOG10_GAMMA = 1.0     # -1.5 (similarity reaches far) to 2.5 (only itself)
SEED = 0

N = 140
rng = np.random.default_rng(SEED)


def make_data():
    """2-D points and their true group (used for the colours only)."""
    if DATASET == "circles":
        y, angle = np.arange(N) % 2, rng.uniform(0, 2 * np.pi, N)
        r = np.where(y == 0, 0.8, 0.3)
        return np.c_[r * np.cos(angle), r * np.sin(angle)] + rng.normal(0, 0.05, (N, 2)), y
    if DATASET == "moons":
        y, t = np.arange(N) % 2, rng.uniform(0, np.pi, N)
        x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
        x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
        return 0.6 * (0.85 * np.c_[x1 - 0.5, x2 - 0.25] + rng.normal(0, 0.08, (N, 2))), y
    y = np.arange(N) % 3
    return np.array([[-0.6, -0.4], [0.6, -0.4], [0, 0.6]])[y] + rng.normal(0, 0.18, (N, 2)), y


def kernel(A, B):
    """Similarity of every row of A with every row of B."""
    if KERNEL == "rbf":
        return np.exp(-10**LOG10_GAMMA * ((A[:, None] - B[None])**2).sum(-1))
    return (A @ B.T + 1)**2 if KERNEL == "poly" else A @ B.T


def centre(K_new, K):
    """Subtracts the feature-space mean. K_new: similarities of some points (rows) to the training points."""
    return K_new - K_new.mean(1, keepdims=True) - K.mean(0) + K.mean()


def linear_pca(X):
    Xc = X - X.mean(0)
    return Xc @ np.linalg.eigh(Xc.T @ Xc)[1][:, ::-1]


def best_split(z, y):
    """Best single threshold on z for two groups: (accuracy, threshold)."""
    right = np.mean((z[None] > z[:, None]) == (y == 1), axis=1)
    accuracy = np.maximum(right, 1 - right)
    return accuracy.max(), z[accuracy.argmax()]


def best_line(Z, y):
    """Best straight line in a 2-D plot: the best threshold over 90 directions (accuracy, normal, offset)."""
    angles = np.pi * np.arange(90) / 90
    normals = np.c_[np.cos(angles), np.sin(angles)] / Z[:, :2].std(0)
    results = [(*best_split(Z[:, :2] @ w, y), w) for w in normals]
    accuracy, offset, w = max(results, key=lambda r: r[0])
    return accuracy, w, offset


# --- compute ------------------------------------------------------------
X, y = make_data()
K = kernel(X, X)
values, vectors = np.linalg.eigh(centre(K, K))
values, vectors = values[::-1], vectors[:, ::-1]
# scaled so that each direction has length 1 in feature space
alpha = vectors[:, :2] / np.sqrt(np.maximum(values[:2], 1e-12))
Z = centre(K, K) @ alpha                       # coordinates = similarities weighted by alpha
share = values / values[values > 0].sum()
Z_linear = linear_pca(X)

# the same formula gives the first coordinate of any new point, here of a whole grid
g1, g2 = np.linspace(-1.4, 1.4, 90), np.linspace(-1.2, 1.2, 78)
grid = np.stack(np.meshgrid(g1, g2), -1).reshape(-1, 2)
surface = (centre(kernel(grid, X), K) @ alpha[:, 0]).reshape(len(g2), len(g1))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9.5, 8), layout="constrained")
top = abs(surface).max()
ax[0, 0].contourf(g1, g2, surface, levels=np.linspace(-top, top, 14), cmap="RdBu_r", alpha=0.45)
ax[0, 0].set(title="input data; shading = kernel PC 1", aspect="equal")
ax[0, 0].grid(False)
ax[0, 1].set(title="linear PCA", xlabel="PC 1", ylabel="PC 2")
gamma = f", γ = {10**LOG10_GAMMA:.3g}" if KERNEL == "rbf" else ""
ax[1, 0].set(title=f"kernel PCA ({KERNEL}{gamma})", xlabel="kernel PC 1", ylabel="kernel PC 2")
for a, points in [(ax[0, 0], X), (ax[0, 1], Z_linear), (ax[1, 0], Z)]:
    for c in np.unique(y):
        here = points[y == c]
        a.scatter(here[:, 0], here[:, 1], s=18, color=f"C{c}", edgecolor="white", lw=0.4, label=f"group {c + 1}")
ax[0, 0].legend(loc="upper right")
if DATASET != "blobs":
    for a, points in [(ax[0, 1], Z_linear), (ax[1, 0], Z)]:
        accuracy, w, offset = best_line(points, y)
        a.set(xlim=a.get_xlim(), ylim=a.get_ylim())      # keep the view on the points
        on_line = w * offset / (w @ w)
        a.axline(on_line, on_line + [-w[1], w[0]], color="k", ls="--", lw=1)
        a.set_title(f"{a.get_title()}: best straight line {accuracy:.0%} right")
ax[1, 1].bar(np.arange(1, 11), share[:10], color=["C0"] * 2 + ["0.75"] * 8)
ax[1, 1].set(title="variance share in feature space (blue = shown)", xlabel="kernel component",
             xticks=range(1, 11), ylim=(0, None))

print(f"data, kernel                   {DATASET}, {KERNEL}{gamma}")
print(f"variance share of PC 1, PC 2   {share[0]:.0%}, {share[1]:.0%}")
if DATASET != "blobs":
    print("groups separated by            PC 1 alone   a straight line in 2-D")
    for name, points in [("linear PCA", Z_linear), ("kernel PCA", Z)]:
        print(f"  {name:<29}{best_split(points[:, 0], y)[0]:>10.0%}{best_line(points, y)[0]:>25.0%}")
plt.show()
