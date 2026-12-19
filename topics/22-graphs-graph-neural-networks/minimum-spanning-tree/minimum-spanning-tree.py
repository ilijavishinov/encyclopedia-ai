"""Minimum spanning trees: Kruskal & Prim.

Connects all points with the least total length, with two greedy algorithms, and
cuts the longest links to get the single-linkage clusters.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "blobs"   # blobs, moons, bridge, random
CLUSTERS = 3     # cut the CLUSTERS - 1 longest links
PARTIAL = 22     # number of links shown in the two "half-way" pictures
SEED = 1


def make_points(rng):
    if DATA == "blobs":
        centres = np.repeat([[0.35, 0.3], [1.2, 0.28], [0.8, 0.8]], 15, axis=0)
        return centres + rng.normal(0, [0.085, 0.075], (45, 2))
    if DATA == "moons":
        a = np.pi * (np.arange(22) + 0.5) / 22
        upper = np.c_[0.62 + 0.36 * np.cos(a), 0.42 + 0.4 * np.sin(a)]
        lower = np.c_[0.95 - 0.36 * np.cos(a), 0.60 - 0.4 * np.sin(a)]
        return np.r_[upper, lower] + rng.normal(0, 0.012, (44, 2))
    if DATA == "bridge":   # two groups joined by a thin trail of points
        left, right = [rng.normal([x, 0.5], [0.09, 0.13], (18, 2)) for x in (0.32, 1.28)]
        return np.r_[left, right, np.c_[np.linspace(0.53, 1.07, 9), rng.normal(0.5, 0.008, 9)]]
    return rng.uniform([0.05, 0.05], [1.55, 0.95], (45, 2))


class UnionFind:
    """Every piece is known by one representative point."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]   # shorten the way for next time
            i = self.parent[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[b] = a
        return a != b


def kruskal(D):
    """Go through all links from short to long; keep those that join two different pieces."""
    n = len(D)
    i, j = np.triu_indices(n, 1)
    pieces, tree, checked = UnionFind(n), [], 0
    for e in np.argsort(D[i, j]):
        checked += 1
        if pieces.union(i[e], j[e]):
            tree.append((i[e], j[e]))
        if len(tree) == n - 1:
            break
    return tree, checked


def prim(D, start=0):
    """Grow one tree: always add the outside point that is closest to it."""
    distance, nearest = D[start].copy(), np.full(len(D), start)
    outside, tree = np.ones(len(D), bool), []
    outside[start] = False
    while outside.any():
        v = int(np.where(outside, distance, np.inf).argmin())
        tree.append((int(nearest[v]), v))
        outside[v] = False
        closer = D[v] < distance
        distance[closer], nearest[closer] = D[v][closer], v
    return tree


def leaf_order(tree):
    """Order of the points under the dendrogram: groups that merge stand next to each other."""
    pieces, group = UnionFind(len(D)), {i: [i] for i in range(len(D))}
    for a, b in sorted(tree, key=lambda e: D[e]):
        a, b = sorted((pieces.find(a), pieces.find(b)), key=lambda r: -len(group[r]))
        pieces.union(a, b)
        group[a] = group[a] + group.pop(b)
    return next(iter(group.values()))


def labels(tree, k):
    pieces = UnionFind(len(D))
    for a, b in sorted(tree, key=lambda e: D[e])[:len(D) - k]:
        pieces.union(a, b)
    root = np.array([pieces.find(i) for i in range(len(D))])
    names, count = np.unique(root, return_counts=True)
    rank = {r: i for i, r in enumerate(names[np.argsort(-count, kind="stable")])}
    return np.array([rank[r] for r in root])


# --- compute ------------------------------------------------------------
X = make_points(np.random.default_rng(SEED))
n = len(X)
D = np.linalg.norm(X[:, None] - X[None], axis=2)
kruskal_tree, checked = kruskal(D)
prim_tree = prim(D)
cluster = labels(kruskal_tree, CLUSTERS)
order, heights = leaf_order(kruskal_tree), sorted(D[e] for e in kruskal_tree)
threshold = np.mean(heights[n - CLUSTERS - 1:n - CLUSTERS + 1]) if CLUSTERS > 1 else heights[-1] * 1.05


# --- draw ---------------------------------------------------------------
def draw_dendrogram(ax):
    """Same merging once more, now with positions: bars at the length of each link."""
    place = {leaf: i for i, leaf in enumerate(order)}
    pieces, top = UnionFind(n), {i: (place[i], 0.0) for i in range(n)}
    for a, b in sorted(kruskal_tree, key=lambda e: D[e]):
        h, a, b = D[a, b], pieces.find(a), pieces.find(b)
        (xa, ha), (xb, hb) = top[a], top[b]
        ax.plot([xa, xa, xb, xb], [ha, h, h, hb], color=f"C{cluster[a] % 8}" if h < threshold else "k", lw=1.5)
        pieces.union(a, b)
        top[pieces.find(a)] = ((xa + xb) / 2, h)


fig, ax = plt.subplot_mosaic([["kruskal", "prim"], ["final", "dendrogram"]], figsize=(10, 7.5),
                             layout="constrained")
for key, tree, title in [("kruskal", kruskal_tree, "Kruskal"), ("prim", prim_tree, "Prim")]:
    for a, b in tree[:PARTIAL]:
        ax[key].plot(*X[[a, b]].T, "k", lw=2, zorder=1)
    ax[key].set_title(f"{title} after {min(PARTIAL, n - 1)} links")
for a, b in kruskal_tree:
    inside = cluster[a] == cluster[b]
    ax["final"].plot(*X[[a, b]].T, color=f"C{cluster[a] % 8}" if inside else "0.5", lw=2.2 if inside else 1.3,
                     ls="-" if inside else "--", zorder=1)
ax["final"].set_title(f"whole tree, cut into {CLUSTERS} clusters (dashed = cut)")
for key in ["kruskal", "prim", "final"]:
    color = [f"C{c % 8}" for c in cluster] if key == "final" else "C0"
    ax[key].scatter(*X.T, s=45, color=color, edgecolor="w", zorder=2)
    ax[key].set(aspect="equal", xticks=[], yticks=[])
draw_dendrogram(ax["dendrogram"])
if CLUSTERS > 1:
    ax["dendrogram"].axhline(threshold, color="C7", ls="--", label=f"cut for {CLUSTERS} clusters")
    ax["dendrogram"].legend(loc="upper left")
ax["dendrogram"].set(title="single-linkage dendrogram", ylabel="link length", xticks=[],
                     ylim=(0, heights[-1] * 1.1))

length = {name: sum(D[e] for e in tree) for name, tree in [("Kruskal", kruskal_tree), ("Prim", prim_tree)]}
print(f"points          {n}, possible links {n * (n - 1) // 2}")
print(f"total length    Kruskal {length['Kruskal']:.3f}, Prim {length['Prim']:.3f}")
print(f"Kruskal checked {checked} links and skipped {checked - (n - 1)}")
print(f"longest link    {heights[-1]:.3f}")
print(f"cluster sizes   {', '.join(map(str, np.bincount(cluster)))}")
plt.show()
