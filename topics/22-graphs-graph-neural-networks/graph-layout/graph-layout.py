"""Graph layout: where should the nodes go?

Draws one network with four methods (forces, stress, spectral, circle), measures how honest
each picture is, and checks whether another random start gives the same picture.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import shortest_path

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "random"   # random, communities, grid, tree, hubs, ring
A_EXPONENT = 0       # attraction: 0 = LinLog, 1 = ForceAtlas2, 2 = Fruchterman-Reingold
START = 1            # number of the random start
SEED = 1             # number of the network


def make_network():
    rng, links = np.random.default_rng(SEED), set()
    if NETWORK == "grid":
        return 48, [(i, i + 1) for i in range(48) if i % 8 < 7] + [(i, i + 8) for i in range(40)]
    if NETWORK == "tree":
        return 50, [(int((i - 1) / (3 if i < 4 else 2.4)), i) for i in range(1, 50)]
    if NETWORK == "ring":
        n = 48
        links = {tuple(sorted((i, (i + k) % n))) for i in range(n) for k in (1, 2)}
        target, chance = 2 * n + 4, lambda i, j: 1
    elif NETWORK == "hubs":                               # new nodes prefer nodes that already have many links
        n, ends = 60, [0]
        for i in range(1, n):
            for _ in range(1 + (rng.random() < 0.35)):
                links.add((int(rng.choice([e for e in ends if e < i])), i))
            ends += [e for link in links if i in link for e in link]
        return n, sorted(links)
    else:                                                 # first a random tree, so that everything is connected
        n, target = 60, 120
        group = 4 if NETWORK == "communities" else 1
        links = {(i % group + group * int(rng.integers(i // group)) if i >= group else i - 1, i) for i in range(1, n)}
        chance = lambda i, j: 1 if group == 1 else 0.6 if i % 4 == j % 4 else 0.05
    while len(links) < target:
        i, j = sorted(rng.choice(n, 2, replace=False).tolist())
        if rng.random() < chance(i, j):
            links.add((i, j))
    return n, sorted(links)


def differences(X):
    d = X[:, None] - X[None]
    return d, np.sqrt((d**2).sum(2)) + 1e-9


def force_layout(a, start, steps=260):
    """Links pull with d^a, all pairs push with 1/d, and the largest allowed step shrinks."""
    X, k = np.random.default_rng(start).uniform(-1, 1, (n, 2)), 1.4 / np.sqrt(n)
    for t in range(steps):
        d, r = differences(X)
        force = (d * (k**2 / r**2 - A * r ** (a - 1.0) / k ** (a - 1.0))[..., None]).sum(1) - 0.15 * k * X
        size = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
        X = X + force / size * np.minimum(size, 0.12 * (1 - t / steps) ** 1.5 + 0.0005)
    return X


def stress_layout(start, steps=120):
    """Every node moves to the average of the places where the other nodes want it (majorization)."""
    X = np.random.default_rng(start).uniform(-1, 1, (n, 2))
    w = 1 / np.where(hops > 0, hops, np.inf) ** 2         # near pairs count more
    for _ in range(steps):
        d, r = differences(X)
        wish = X[None] + d * (0.2 * hops / r)[..., None]  # at the right distance from node j
        X = (w[..., None] * wish).sum(1) / w.sum(1, keepdims=True)
    return X


def stress(X):
    """Mean squared relative error of the drawn distances, after the best rescaling."""
    i, j = np.triu_indices(n, 1)
    d, g = differences(X)[1][i, j], hops[i, j]
    scale = np.sum(d / g) / np.sum(d**2 / g**2)
    return np.mean((scale * d / g - 1) ** 2), scale


def crossings(X):
    def side(p, q, r):                                    # on which side of the line p-q does r lie?
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    a, b = np.triu_indices(len(links), 1)
    e = np.array(links)
    (p, q), (r, s) = e[a].T, e[b].T
    separate = (p != r) & (p != s) & (q != r) & (q != s)
    cross = (side(X[p], X[q], X[r]) * side(X[p], X[q], X[s]) < 0) & (side(X[r], X[s], X[p]) * side(X[r], X[s], X[q]) < 0)
    return int(np.sum(separate & cross))


# --- compute ------------------------------------------------------------
n, links = make_network()
A = np.zeros((n, n))
A[tuple(np.array(links).T)] = 1
A = np.maximum(A, A.T)
hops = shortest_path(A, unweighted=True)
angle = 2 * np.pi * np.arange(n) / n
pictures = {
    "forces": force_layout(A_EXPONENT, START),
    "stress": stress_layout(START),
    "spectral": np.linalg.eigh(np.diag(A.sum(1)) - A)[1][:, 1:3],     # the two slowest Laplacian patterns
    "circle": np.c_[np.sin(angle), np.cos(angle)],
}
again = force_layout(A_EXPONENT, START + 1)
first = pictures["forces"]
sector = (np.arctan2(*(first - first.mean(0)).T[::-1]) // (np.pi / 3) % 6).astype(int)   # colour = direction in picture 1
upper = np.triu_indices(n, 1)
starts = [differences(force_layout(A_EXPONENT, s))[1][upper] for s in range(1, 5)]
agreement = np.corrcoef(starts)[np.triu_indices(4, 1)].mean()

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
panels = [("forces", first, f"forces, start {START}"), ("again", again, f"forces, start {START + 1} (same colours)"),
          ("stress", pictures["stress"], "stress"), ("spectral", pictures["spectral"], "spectral"),
          ("circle", pictures["circle"], "circle")]
for ax, (_, X, title) in zip(axes.flat, panels):
    for i, j in links:
        ax.plot(*X[[i, j]].T, color="0.75", lw=0.8, zorder=1)
    ax.scatter(*X.T, s=15 + 8 * A.sum(1), c=[f"C{s}" for s in sector], edgecolor="white", lw=0.5, zorder=2)
    ax.set_title(f"{title}\nstress {stress(X)[0]:.2f}, {crossings(X)} crossings")
    ax.axis("equal")
    ax.axis("off")
ax = axes[1, 2]
jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(upper[0]))
ax.plot(hops[upper] + jitter, differences(first)[1][upper] * stress(first)[1], ".", ms=2, alpha=0.4)
ax.plot([0, hops.max()], [0, hops.max()], "k--", label="perfect map")
ax.set(title="forces: is the picture honest?", xlabel="distance in the network", ylabel="distance in the picture")
ax.legend()

print(f"network    {NETWORK}: {n} nodes, {len(links)} links, longest path {hops.max():.0f}")
for name, X in pictures.items():
    print(f"{name:<10} stress {stress(X)[0]:.3f}, {crossings(X)} crossings")
print(f"agreement  {agreement:.0%} between the distances in four force layouts with different starts")
if NETWORK == "communities":
    same = (upper[0] % 4) == (upper[1] % 4)
    print(f"gap        communities are {np.mean([d[~same].mean() / d[same].mean() for d in starts]):.1f} times "
          "as far apart as nodes inside them")
plt.show()
