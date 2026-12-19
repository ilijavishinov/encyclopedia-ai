"""k-means clustering with Lloyd's algorithm.

Alternates "assign every point to its nearest centroid" and "move every centroid to
the mean of its points", and draws the elbow plot for k = 1 to 8.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 3                # number of clusters
INIT = "random"      # random, k-means++
DATASET = "blobs"    # blobs, stretched, rings, uniform
SEED = 3
N = 260 if DATASET == "rings" else 240


def make_data(rng):
    if DATASET == "blobs":                                  # four round groups
        centres = np.array([[-0.6, 0.5], [0.55, 0.6], [0.1, -0.55], [-0.75, -0.5]])
        return centres[np.arange(N) % 4] + rng.normal(0, 0.15, (N, 2))
    if DATASET == "stretched":                              # three long parallel groups
        t, row = rng.normal(0, 0.5, N), np.arange(N) % 3 - 1
        return np.c_[0.9 * t, 0.5 * row + 0.35 * t] + rng.normal(0, 0.06, (N, 2))
    if DATASET == "rings":
        radius, angle = np.where(np.arange(N) % 2 == 0, 0.8, 0.3), rng.uniform(0, 2 * np.pi, N)
        return 1.1 * (np.c_[radius * np.cos(angle), radius * np.sin(angle)] + rng.normal(0, 0.05, (N, 2)))
    return rng.uniform(-1, 1, (N, 2))


def squared_distances(X, centroids):
    return ((X[:, None] - centroids) ** 2).sum(-1)          # points x centroids


def initial_centroids(X, k, rng):
    if INIT == "random":
        return X[rng.choice(len(X), k, replace=False)]
    chosen = [rng.integers(len(X))]                         # k-means++: far-away points are more likely
    while len(chosen) < k:
        d2 = squared_distances(X, X[chosen]).min(1)
        chosen.append(rng.choice(len(X), p=d2 / d2.sum()))
    return X[chosen]


def lloyd(X, centroids):
    """Yields (centroids, labels, inertia) at the start and after every half-step until nothing improves."""
    d2 = squared_distances(X, centroids)
    labels, inertia = d2.argmin(1), d2.min(1).sum()
    yield centroids, labels, inertia
    while True:
        previous = inertia
        d2 = squared_distances(X, centroids)                # 1. assign
        labels, inertia = d2.argmin(1), d2.min(1).sum()
        yield centroids, labels, inertia
        # 2. update (an empty cluster keeps its centroid)
        centroids = np.array([X[labels == j].mean(0) if (labels == j).any() else c for j, c in enumerate(centroids)])
        inertia = ((X - centroids[labels]) ** 2).sum()
        yield centroids, labels, inertia
        if previous - inertia < 1e-9:
            return


def best_inertia(X, k, rng, restarts=5):
    return min(list(lloyd(X, initial_centroids(X, k, rng)))[-1][2] for _ in range(restarts))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = make_data(rng)
steps = list(lloyd(X, initial_centroids(X, K, rng)))
history = [inertia for _, _, inertia in steps]
elbow = [best_inertia(X, k, rng) for k in range(1, 9)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["start", "start", "second", "second", "end", "end"],
                              ["history", "history", "history", "elbow", "elbow", "elbow"]],
                             figsize=(10, 6.3), height_ratios=[1.35, 1], layout="constrained")
colours = np.array(["C0", "C1", "C2", "C6", "C4", "C3", "C5", "C7"])
g = np.linspace(-1.5, 1.5, 200)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
last = len(steps) - 1
for name, s, title in [("start", 0, "start"), ("second", 2, "after assign + update"), ("end", last, f"end: after {last} steps")]:
    centroids, labels, inertia = steps[s]
    cells = squared_distances(grid, centroids).argmin(1).reshape(200, 200)
    ax[name].contourf(g, g, cells, np.arange(K + 1) - 0.5, colors=colours[:K], alpha=0.15)
    ax[name].scatter(*X.T, s=9, color="0.45" if s == 0 else colours[labels])
    ax[name].scatter(*centroids.T, s=150, color=colours[:K], edgecolor="k", lw=1.5, zorder=3)
    for j, c in enumerate(centroids):
        ax[name].text(*c, j + 1, color="white", weight="bold", ha="center", va="center", fontsize=9, zorder=4)
    ax[name].set(title=f"{title}, J = {inertia:.1f}", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    ax[name].grid(False)

ax["history"].plot(history, "o-", ms=4)
ax["history"].set(title="inertia J after each step", xlabel="step (assign, update, assign, ...)", ylim=(0, None))
ax["elbow"].plot(range(1, 9), elbow, "o-", ms=5)
ax["elbow"].plot(K, elbow[K - 1], "o", ms=9, color="C1", label=f"k = {K}")
ax["elbow"].set(title="elbow plot: best J of 5 starts", xlabel="k", ylim=(0, None))
ax["elbow"].legend()

print(f"inertia J       {history[-1]:.3f} after {last} steps (start: {history[0]:.3f})")
print(f"cluster sizes   {' · '.join(str(n) for n in np.bincount(steps[-1][1], minlength=K))}")
print(f"best of 5 starts with k = {K}: J = {elbow[K - 1]:.3f}")
print("elbow, k = 1..8 " + "  ".join(f"{v:.1f}" for v in elbow))
plt.show()
