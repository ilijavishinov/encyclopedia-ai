"""UMAP: a neighbour graph laid out with springs.

Builds a weighted nearest-neighbour graph in 10 dimensions and places the
points in 2-D: edges pull their two ends together, random pairs push apart.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

# --- knobs (same as on the page) ---------------------------------------
N_NEIGHBORS = 12      # 3 to 40
MIN_DIST = 0.1        # how tightly points may pack, 0 to 0.99
DATASET = "clusters"  # clusters, chain (5 clusters on a chain), ring (noisy ring + blob)
EPOCHS = 300
SEED = 11

N, DIM = 300, 10
NEGATIVES = 5         # random pushes per pulled edge
rng = np.random.default_rng(SEED)


def make_data():
    """Points in 10 dimensions and their group (used for the colours only)."""
    group = np.arange(N) % 5
    centers = rng.normal(0, 3, (5, DIM))
    if DATASET == "chain":
        centers = np.zeros((5, DIM))
        centers[:, 0], centers[:, 1] = 4 * np.arange(5), 2 * (np.arange(5) % 2)
    X = centers[group] + rng.normal(size=(N, DIM))
    if DATASET == "ring":                      # groups 0-3 become the four quarters of a ring
        on_ring = group < 4
        angle = rng.uniform(0, 2 * np.pi, on_ring.sum())
        X[on_ring] = rng.normal(0, 0.6, (on_ring.sum(), DIM))
        X[on_ring, :2] += 6 * np.c_[np.cos(angle), np.sin(angle)]
        group[on_ring] = angle // (np.pi / 2)
    return X, group


def fuzzy_graph(X):
    """Weights w = a + b - ab, where a = "i likes j" and b = "j likes i"."""
    D = np.sqrt(((X[:, None] - X[None])**2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nearest = np.argsort(D, axis=1)[:, :N_NEIGHBORS]
    d = np.take_along_axis(D, nearest, 1)
    beyond = d - d[:, :1]                      # distance beyond the nearest neighbour (rho)
    low, high = np.full(N, 1e-4), np.full(N, 100.0)
    for _ in range(50):                        # bisection: the weights of every point sum to log2(k)
        sigma = (low + high) / 2
        too_big = np.exp(-beyond / sigma[:, None]).sum(1) > np.log2(N_NEIGHBORS)
        low, high = np.where(too_big, low, sigma), np.where(too_big, sigma, high)
    W = np.zeros((N, N))
    np.put_along_axis(W, nearest, np.exp(-beyond / sigma[:, None]), 1)
    return W + W.T - W * W.T


def fit_curve(min_dist):
    """a, b such that 1 / (1 + a d^2b) looks like: 1 up to min_dist, then an exponential decay."""
    d = np.linspace(0.01, 3, 60)
    target = np.where(d < min_dist, 1, np.exp(-(d - min_dist)))
    grid = [(a, b) for a in np.arange(0.2, 4.001, 0.05) for b in np.arange(0.4, 1.59, 0.02)]
    return min(grid, key=lambda ab: np.sum((1 / (1 + ab[0] * d**(2 * ab[1])) - target)**2))


def layout(W, a, b, batch=50):
    """Gradient descent on sampled edges. An edge is used with probability w in every epoch."""
    Y = rng.normal(0, 5, (N, 2))
    ends = np.array(np.nonzero(np.triu(W))).T
    weight = W[ends[:, 0], ends[:, 1]]
    for epoch in range(EPOCHS):
        rate = 1 - epoch / EPOCHS
        edges = rng.permutation(ends[rng.uniform(size=len(ends)) < weight])
        edges = np.where(rng.uniform(size=(len(edges), 1)) < 0.5, edges, edges[:, ::-1])
        for k in range(0, len(edges), batch):  # the page moves after every edge; small batches are faster
            i, j = edges[k:k + batch].T
            diff = Y[i] - Y[j]
            d2 = (diff**2).sum(1, keepdims=True) + 1e-6
            pull = np.clip(-2 * a * b * d2**(b - 1) / (1 + a * d2**b) * diff, -4, 4)
            np.add.at(Y, i, rate * pull)
            np.add.at(Y, j, -rate * pull)
            i, other = np.repeat(i, NEGATIVES), rng.integers(0, N, NEGATIVES * len(i))
            diff = Y[i] - Y[other]             # zero, so no push, when a point draws itself
            d2 = (diff**2).sum(1, keepdims=True) + 1e-3
            push = np.clip(2 * b / ((0.001 + d2) * (1 + a * d2**b)) * diff, -4, 4)
            np.add.at(Y, i, rate * push)
    return Y


# --- compute ------------------------------------------------------------
X, group = make_data()
W = fuzzy_graph(X)
a, b = fit_curve(MIN_DIST)
Y = layout(W, a, b)
Xc = X - X.mean(0)
Y_pca = Xc @ np.linalg.eigh(Xc.T @ Xc)[1][:, :-3:-1]


def tightness(Z):
    """Typical distance of a point to the centre of its group / typical distance between two centres."""
    centers = np.array([Z[group == c].mean(0) for c in range(5)])
    inside = np.median(np.linalg.norm(Z - centers[group], axis=1))
    between = np.linalg.norm(centers[:, None] - centers[None], axis=-1)[np.triu_indices(5, 1)]
    return inside / np.median(between)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["umap", "umap"], ["pca", "curve"]], figsize=(9, 9.5), height_ratios=[1.7, 1],
                             layout="constrained")
i, j = np.nonzero(np.triu(W) > 0.5)
ax["umap"].add_collection(LineCollection(np.stack([Y[i], Y[j]], 1), color="0.75", lw=0.5, zorder=1))
ax["umap"].set_title(f"UMAP after {EPOCHS} epochs (grey lines = strong edges), n_neighbors = {N_NEIGHBORS}, "
                     f"min_dist = {MIN_DIST}")
ax["pca"].set_title("PCA of the same 10-D data")
for key, Z in [("umap", Y), ("pca", Y_pca)]:
    for c in range(5):
        ax[key].scatter(*Z[group == c].T, s=16, color=f"C{c}", label=f"group {c + 1}")
ax["umap"].legend()
d = np.linspace(0, 3, 200)
ax["curve"].plot(d, np.where(d < MIN_DIST, 1, np.exp(-(d - MIN_DIST))), "k--", lw=1, label="wanted shape")
ax["curve"].plot(d, 1 / (1 + a * d**(2 * b)), color="C0", lw=2, label=f"q with a = {a:.2f}, b = {b:.2f}")
ax["curve"].set(title="similarity q on the map", xlabel="distance on the map", ylim=(0, 1.05))
ax["curve"].legend()

print(f"graph edges            {np.count_nonzero(np.triu(W))}")
print(f"fitted a, b            {a:.2f}, {b:.2f}")
print(f"spread inside groups / distance between groups:  UMAP {tightness(Y):.2f}, PCA {tightness(Y_pca):.2f}")
plt.show()
