"""Agglomerative hierarchical clustering and the dendrogram.

Starts with every point as its own cluster and merges the closest pair again and again.
The linkage decides what "closest" means for groups; all four linkages are compared.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "blobs"    # blobs, moons, bridge
LINKAGE = "ward"     # single, complete, average, ward
K = 3                # number of clusters after cutting the tree
SEED = 1


def make_data(rng):
    if DATASET == "blobs":                                     # three round groups of 20
        angle = 2 * np.pi * (np.arange(60) % 3) / 3 + 0.5
        return 0.62 * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.16, (60, 2))
    if DATASET == "moons":
        t, sign = np.pi * rng.random(70), 1 - 2 * (np.arange(70) % 2)
        return 0.85 * np.c_[sign * (np.cos(t) - 0.5), sign * (np.sin(t) - 0.25)] + rng.normal(0, 0.06, (70, 2))
    blobs = rng.normal(0, 0.13, (60, 2)) + np.repeat([[-0.7, 0], [0.7, 0]], 30, axis=0)
    return np.vstack([blobs, np.c_[np.linspace(-0.42, 0.42, 9), rng.normal(0, 0.02, 9)]])   # thin bridge


def agglomerate(X, linkage):
    """List of merges (cluster a, cluster b, height). Points are 0..n-1, the s-th merge creates cluster n+s."""
    n = len(X)
    D = np.linalg.norm(X[:, None] - X, axis=-1)
    if linkage == "ward":
        D = D**2                                               # Ward works with squared distances
    np.fill_diagonal(D, np.inf)
    size, name, merges = np.ones(n), np.arange(n), []
    for s in range(n - 1):
        i, j = sorted(np.unravel_index(D.argmin(), D.shape))   # closest pair of clusters
        di, dj, dij, ni, nj = D[i], D[j], D[i, j], size[i], size[j]
        # Lance-Williams: distance from the merged cluster to all others, from old distances only
        if linkage == "single":
            new = np.minimum(di, dj)
        elif linkage == "complete":
            new = np.maximum(di, dj)
        elif linkage == "average":
            new = (ni * di + nj * dj) / (ni + nj)
        else:
            new = ((ni + size) * di + (nj + size) * dj - size * np.where(np.isinf(di), 0, dij)) / (ni + nj + size)
        merges.append((name[i], name[j], np.sqrt(dij) if linkage == "ward" else dij))
        D[i], D[:, i] = new, new                               # slot i now holds the merged cluster ...
        D[j], D[:, j] = np.inf, np.inf                         # ... and slot j is empty
        D[i, i] = np.inf
        size[i], name[i] = ni + nj, n + s
    return merges


def cut(merges, n, k):
    """Labels after undoing the last k - 1 merges, numbered in order of first appearance."""
    members = {i: [i] for i in range(n)}
    for s, (a, b, _) in enumerate(merges[:n - k]):
        members[n + s] = members.pop(a) + members.pop(b)
    labels = np.zeros(n, int)
    for c, points in enumerate(sorted(members.values(), key=min)):
        labels[points] = c
    return labels


def draw_dendrogram(ax, merges, labels, height):
    n = len(labels)
    children = {n + s: (a, b) for s, (a, b, _) in enumerate(merges)}
    leaves = lambda v: [v] if v < n else leaves(children[v][0]) + leaves(children[v][1])
    order = leaves(2 * n - 2)                                  # leaf order without crossing lines
    x, y = {v: i for i, v in enumerate(order)}, dict.fromkeys(order, 0)
    for s, (a, b, h) in enumerate(merges):
        colour = f"C{labels[leaves(a)[0]] % 8}" if h < height else "0.6"
        ax.plot([x[a], x[a], x[b], x[b]], [y[a], h, h, y[b]], color=colour, lw=1.3)
        x[n + s], y[n + s] = (x[a] + x[b]) / 2, h


# --- compute ------------------------------------------------------------
X = make_data(np.random.default_rng(SEED))
n = len(X)
trees = {name: agglomerate(X, name) for name in ["single", "complete", "average", "ward"]}
merges = trees[LINKAGE]
labels = cut(merges, n, K)
heights = np.array([h for _, _, h in merges])
cut_height = (heights[n - K] + heights[n - K - 1]) / 2 if K > 1 else 1.02 * heights[-1]
suggested_k = n - 1 - np.diff(heights).argmax()                # cut inside the largest jump

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data"] * 2 + ["tree"] * 2, ["single", "complete", "average", "ward"]],
                             figsize=(10, 6.8), height_ratios=[1.6, 1], layout="constrained")
ax["data"].scatter(*X.T, c=[f"C{c % 8}" for c in labels], s=30)
ax["data"].set(title=f"{LINKAGE} linkage, {K} clusters", aspect="equal")
draw_dendrogram(ax["tree"], merges, labels, cut_height)
ax["tree"].axhline(cut_height, color="k", ls="--", lw=1.2, label=f"cut: {K} clusters")
ax["tree"].set(title="dendrogram", ylabel="merge height", xticks=[], ylim=(0, 1.12 * heights[-1]))
ax["tree"].legend(loc="upper right")
for name, tree in trees.items():
    ax[name].scatter(*X.T, c=[f"C{c % 8}" for c in cut(tree, n, K)], s=10)
    ax[name].set(title=f"{name}, {K} clusters", aspect="equal", xticks=[], yticks=[])

print(f"{LINKAGE} linkage, {n} points: cut at height {cut_height:.3f} for {K} clusters, "
      f"largest gap suggests k = {suggested_k}")
for name, tree in trees.items():
    print(f"{name:<9} cluster sizes {np.bincount(cut(tree, n, K)).tolist()}, last merge at {tree[-1][2]:.3f}")
plt.show()
