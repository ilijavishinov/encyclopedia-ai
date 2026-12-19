"""Spectral clustering (Ng, Jordan & Weiss).

Builds a similarity graph, uses the eigenvectors of its normalised Laplacian as new
coordinates, and runs k-means there. Compared with k-means on the raw points.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "circles"   # circles, moons, blobs
K = 2                 # number of clusters (use 3 for the blobs)
LOG10_SIGMA = -1.0    # width of the similarity kernel, -1.6 to 0.3
GRAPH = "knn"         # knn (10 nearest neighbours), full
SEED = 1
N, NEIGHBOURS = 140, 10


def make_data(rng):
    t = rng.random(N)
    if DATASET == "blobs":
        y = np.arange(N) % 3
        angle = 2 * np.pi * y / 3 + 0.5
        return 0.62 * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.15, (N, 2)), y
    y = np.arange(N) % 2
    if DATASET == "moons":
        sign, noise = 1 - 2 * y, 0.07
        X = 0.85 * np.c_[sign * (np.cos(np.pi * t) - 0.5), sign * (np.sin(np.pi * t) - 0.25)]
    else:
        radius, noise = np.where(y == 0, 0.8, 0.3), 0.05
        X = np.c_[radius * np.cos(2 * np.pi * t), radius * np.sin(2 * np.pi * t)]
    return X + rng.normal(0, noise, (N, 2)), y


def similarity_graph(X, sigma):
    W = np.exp(-((X[:, None] - X) ** 2).sum(-1) / (2 * sigma**2))
    np.fill_diagonal(W, 0)
    if GRAPH == "knn":                                      # keep only the strongest links of each point
        threshold = np.sort(W, axis=1)[:, -NEIGHBOURS]
        keep = (W >= threshold[:, None]) & (W > 0)
        W = np.where(keep | keep.T, np.maximum(W, 1e-6), 0)
    return W


def spectral_embedding(W, k):
    """The k smoothest eigenvectors, one row per point, and all eigenvalues of the normalised Laplacian."""
    degree = np.maximum(W.sum(1), 1e-12)
    laplacian = np.eye(len(W)) - W / np.sqrt(np.outer(degree, degree))
    values, vectors = np.linalg.eigh(laplacian)             # sorted from small to large
    U = vectors[:, :k]
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12), values


def k_means(X, k, rng, restarts=8, iterations=50):
    best = np.inf, None
    for _ in range(restarts):
        C = X[[rng.integers(len(X))]]                       # k-means++ start
        while len(C) < k:
            d2 = ((X[:, None] - C) ** 2).sum(-1).min(1)
            C = np.vstack([C, X[rng.choice(len(X), p=d2 / d2.sum())]])
        for _ in range(iterations):
            label = ((X[:, None] - C) ** 2).sum(-1).argmin(1)
            C = np.array([X[label == j].mean(0) if (label == j).any() else C[j] for j in range(k)])
        error = ((X - C[label]) ** 2).sum()
        if error < best[0]:
            best = error, label
    return best[1]


def accuracy(label, y):
    """Every cluster votes for its most common true class."""
    return sum(np.bincount(y[label == c]).max() for c in np.unique(label)) / len(y)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X, y = make_data(rng)
sigma = 10**LOG10_SIGMA
W = similarity_graph(X, sigma)
embedding, values = spectral_embedding(W, K)
spectral, plain = k_means(embedding, K, rng), k_means(X, K, rng)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["spectral", "plain"], ["embedding", "values"]], figsize=(9, 8.2),
                             height_ratios=[1.35, 1], layout="constrained")
colours = np.array(["C0", "C1", "C2", "C3", "C4"])
i, j = np.nonzero(np.triu(W))
ax["spectral"].plot(np.c_[X[i, 0], X[j, 0]].T, np.c_[X[i, 1], X[j, 1]].T, color="0.6",
                    lw=0.6, alpha=0.5 if GRAPH == "knn" else 0.03, zorder=1)
for name, label, title in [("spectral", spectral, "spectral clustering"), ("plain", plain, "plain k-means")]:
    ax[name].scatter(*X.T, color=colours[label], s=26, zorder=2)
    ax[name].set(title=f"{title}: {accuracy(label, y):.1%} correct", aspect="equal")
    ax[name].grid(False)
jitter = rng.normal(0, 0.015, (N, 2))                       # otherwise the points hide each other
ax["embedding"].scatter(*(embedding[:, :2] + jitter).T, color=colours[spectral], s=16, alpha=0.6)
ax["embedding"].set(title="the same points in the spectral embedding (jittered)", xlabel="eigenvector 1", ylabel="eigenvector 2")
bars = np.arange(1, 11)
ax["values"].bar(bars, np.maximum(values[:10], 0), color=np.where(bars <= K, "C0", "0.8"))
ax["values"].set(title=f"eigenvalues of the Laplacian (blue = first {K})", xlabel="number", xticks=bars)

ratio = (values[K] + 1e-9) / (values[K - 1] + 1e-9)
print(f"spectral clustering   {accuracy(spectral, y):.1%} correct")
print(f"plain k-means         {accuracy(plain, y):.1%} correct")
print(f"eigengap after k = {K}  {values[K] - values[K - 1]:.4f}  (ratio {ratio:.1f}), sigma = {sigma:.3f}")
print("smallest eigenvalues  " + "  ".join(f"{max(v, 0):.4f}" for v in values[:6]))
plt.show()
