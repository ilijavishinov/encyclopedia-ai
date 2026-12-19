"""Random graphs: the birth of the giant component.

Adds links at random, one by one, and tracks the largest connected piece.
Compares the simulation with theory for four ways of handing out the links.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PATTERN = "equal chances"  # equal chances, all equal, uneven, a few popular nodes
C = 1.5                    # average degree of the drawn graph
CURVE_NODES = 1000         # size of the network behind the simulated curve
SEED = 1

DRAWN = 200                # nodes in the picture
C_MAX = 6
COLORS = {"equal chances": "C0", "all equal": "C2", "uneven": "C3", "a few popular nodes": "C6"}


def popularity(pattern, n, rng=None):
    """How strongly each node attracts links (average 1): constant, exponential or Pareto(1.5) cut at 60."""
    u = (np.arange(n) + (0.5 if rng is None else rng.random(n))) / n
    x = {"uneven": -np.log(1 - u),
         "a few popular nodes": (1 - u * (1 - 60**-1.5)) ** (-1 / 1.5)}.get(pattern, np.ones(n))
    return x / x.mean()


def arrivals(pattern, n, rng):
    """Links in order of arrival: the first c*n/2 of them are the graph with average degree c."""
    m = round(C_MAX * n / 2)
    if pattern == "all equal":            # each round pairs up all nodes: degrees differ by at most 1
        return np.concatenate([rng.permutation(n).reshape(-1, 2) for _ in range(C_MAX)])[:m]
    w = popularity(pattern, n, rng)
    links, seen = [], set()
    while len(links) < m:
        for a, b in rng.choice(n, (m, 2), p=w / n):
            key = (min(a, b), max(a, b))
            if a != b and key not in seen and len(links) < m:
                seen.add(key)
                links.append(key)
    return np.array(links)


def grow(n, links):
    """Union-find: share of the largest and second-largest piece after every n/40 links."""
    parent, size, curve = np.arange(n), np.ones(n, int), [(0, 1 / n, 1 / n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for t, (a, b) in enumerate(links, 1):
        a, b = root(a), root(b)
        if a != b:
            parent[b] = a
            size[a] += size[b]
            size[b] = 0                   # only roots keep a size
        if t % max(1, n // 40) == 0:
            second, first = np.partition(size, -2)[-2:]
            curve.append((2 * t / n, first / n, second / n))
    return np.array(curve), np.array([root(i) for i in range(n)])


def giant_theory(pattern, c):
    """u = chance that a link leads to no giant piece: solve u = G1(u); then S = 1 - G0(u)."""
    if c == 0:
        return 0
    if pattern == "all equal":            # a share f has one link more than the rest
        d, f = int(c), c - int(c)
        g0 = lambda z: (1 - f) * z**d + f * z ** (d + 1)
        g1 = lambda z: ((1 - f) * d * z ** max(d - 1, 0) + f * (d + 1) * z**d) / c
    else:                                 # degrees are Poisson with mean c * popularity
        w = c * popularity(pattern, 400)
        g0 = lambda z: np.exp(w * (z - 1)).mean()
        g1 = lambda z: (w * np.exp(w * (z - 1))).mean() / c
    u = 0.0
    for _ in range(400):
        u = g1(u)
    return 1 - g0(u)


def degree_theory(pattern, c, k_max):
    p = np.zeros(k_max + 1)
    if pattern == "all equal":
        p[int(c)], p[int(c) + 1] = 1 - c % 1, c % 1
        return p
    w = c * popularity(pattern, 400)
    term = np.exp(-w)                     # Poisson probabilities, one factor at a time
    for k in range(k_max + 1):
        p[k] = term.mean()
        term = term * w / (k + 1)
    return p


def spring_layout(n, links, steps=250, seed=4):
    k, X = 1.25 / np.sqrt(n), np.random.default_rng(seed).uniform(-1, 1, (n, 2))
    A = np.zeros((n, n))
    A[links[:, 0], links[:, 1]] = A[links[:, 1], links[:, 0]] = 1
    for t in range(steps):
        d = X[:, None] - X[None]
        r2 = (d**2).sum(-1) + 1e-5
        force = (d * (k**2 / r2 * (r2 < 0.12) - A * np.sqrt(r2) / k)[..., None]).sum(1) - 0.55 * X
        size = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
        X += force / size * np.minimum(size, 0.1 * (1 - t / steps) + 0.002)
    return X


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
links = arrivals(PATTERN, DRAWN, rng)[:round(C * DRAWN / 2)]
_, piece = grow(DRAWN, links)
sizes = np.bincount(piece, minlength=DRAWN)
degree = np.bincount(links.ravel(), minlength=DRAWN)
curve, _ = grow(CURVE_NODES, arrivals(PATTERN, CURVE_NODES, rng))
grid = np.sort(np.r_[np.linspace(0, C_MAX, 61), np.linspace(0.9, 1.3, 9), 1.9999, 2.0001])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "graph"], ["size", "degree"]], figsize=(9, 8),
                             height_ratios=[1.5, 1], width_ratios=[1.7, 1], layout="constrained")
X, order = spring_layout(DRAWN, links), np.argsort(-sizes)
color = np.where(sizes[piece] > 1, "C2", "0.6")
color[piece == order[1]], color[piece == order[0]] = "C1", "C0"
for i, j in links:
    ax["graph"].plot(*X[[i, j]].T, color=color[i], lw=1, alpha=0.5, zorder=1)
ax["graph"].scatter(*X.T, s=12 + 7 * degree, c=color, edgecolor="white", lw=0.5, zorder=2)
ax["graph"].set_title(f"{DRAWN} nodes, {len(links)} links: largest piece blue, second orange, others green")
ax["graph"].axis("off")
for name, col in COLORS.items():
    main = name == PATTERN
    ax["size"].plot(grid, [giant_theory(name, c) for c in grid], color=col, label=name,
                    lw=2.4 if main else 1.2, ls="-" if main else "--")
ax["size"].plot(curve[:, 0], curve[:, 1], ".", color=COLORS[PATTERN], ms=4, alpha=0.6,
                label=f"simulated, {CURVE_NODES} nodes")
ax["size"].plot(curve[:, 0], curve[:, 2], color="C1", label="second largest")
ax["size"].axvline(C, color="k", ls=":")
ax["size"].set(xlabel="average degree c", ylabel="share of all nodes", title="largest piece (lines: theory)")
ax["size"].legend(loc="center right")
ks = np.arange(16)
ax["degree"].bar(ks, np.bincount(np.minimum(degree, 15), minlength=16) / DRAWN, color=COLORS[PATTERN],
                 alpha=0.6, label="drawn graph")
ax["degree"].plot(ks, degree_theory(PATTERN, C, 15), "k.", label="theory")
ax["degree"].set(xlabel="degree k (last bar: 15 or more)", title="share of nodes by degree", xticks=ks[::3])
ax["degree"].legend()

threshold = 2 if PATTERN == "all equal" else 1 / np.mean(popularity(PATTERN, 400) ** 2)
print(f"pattern            {PATTERN}, average degree {C}")
print(f"threshold          c = {threshold:.2f}")
print(f"largest piece      {sizes.max() / DRAWN:.1%} of {DRAWN} nodes, "
      f"theory for infinitely many {giant_theory(PATTERN, C):.1%}")
print(f"<k^2> / <k>        {np.mean(degree**2) / degree.mean():.2f} (a giant piece exists if above 2)")
print(f"nodes without link {np.sum(degree == 0)}")
plt.show()
