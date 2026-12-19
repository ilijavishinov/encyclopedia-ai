"""HDBSCAN & OPTICS: density clustering without one global radius.

Computes the OPTICS reachability plot and the full HDBSCAN procedure (spanning tree,
condensed tree, stability) and compares the result with the best single radius.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "density"     # density, moons, nested, uniform
MIN_PTS = 6             # smoothing: neighbours needed to call a place crowded
MIN_CLUSTER_SIZE = 15
RADIUS = 0.1            # one radius for everybody, as in DBSCAN
SEED = 1


def make_data(rng):
    def blob(n, x, y, sd):
        return rng.normal([x, y], sd, (n, 2))
    def noise(n):
        return rng.uniform([-1.2, -0.9], [1.2, 0.9], (n, 2))
    if DATASET == "density":
        parts = [blob(70, -0.75, 0.45, 0.05), blob(70, -0.5, 0.45, 0.05), blob(110, 0.45, -0.2, 0.24), noise(25)]
    elif DATASET == "moons":
        t = rng.uniform(0, np.pi, (2, 120))
        moons = [np.c_[np.cos(t[0]) - 0.5, np.sin(t[0]) - 0.25], np.c_[0.5 - np.cos(t[1]), 0.25 - np.sin(t[1])]]
        parts = [0.85 * m + rng.normal(0, 0.06, m.shape) for m in moons] + [noise(35)]
    elif DATASET == "nested":
        parts = [blob(60, -0.55, 0.1, 0.06), blob(60, 0.05, 0.1, 0.06), blob(100, -0.25, 0.05, 0.38),
                 blob(60, 0.95, -0.5, 0.1)]
    else:
        parts = [noise(260)]
    truth = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    if DATASET != "nested":
        truth[truth == len(parts) - 1] = -1       # the last part is noise
    return np.vstack(parts), truth


def optics(D, core):
    """Always visit the cheapest reachable point next."""
    reach, left, order, now = np.full(len(D), np.inf), np.ones(len(D), bool), [], core.argmin()
    for _ in range(len(D)):
        order.append(now)
        left[now] = False
        reach[left] = np.minimum(reach[left], np.maximum(core[now], D[now, left]))
        now = np.where(left, reach, np.inf).argmin() if left.any() else None
    return np.array(order), reach


def cut(order, reach, core, eps):
    """DBSCAN clusters for one radius, read off the OPTICS ordering."""
    label, c = np.full(len(order), -1), -1
    for p in order:
        if reach[p] > eps:
            if core[p] > eps:
                continue                          # noise
            c += 1
        label[p] = c
    return label


def merge_tree(M):
    """Single linkage: Prim's spanning tree, then join the pieces from short to long edges."""
    n = len(M)
    best, parent, left, edges, now = np.full(n, np.inf), np.zeros(n, int), np.ones(n, bool), [], 0
    for _ in range(n - 1):
        left[now] = False
        closer = left & (M[now] < best)
        best[closer], parent[closer] = M[now][closer], now
        now = np.where(left, best, np.inf).argmin()
        edges.append((best[now], parent[now], now))
    root, members, merges = np.arange(n), {i: [i] for i in range(n)}, {}
    for new, (d, i, j) in enumerate(sorted(edges), n):
        a, b = root[i], root[j]
        members[new] = members[a] + members[b]
        root[members[new]] = new
        merges[new] = (a, b, 1 / max(d, 1e-6))    # density level lambda = 1 / distance
    return merges, members


def hdbscan(M, min_size):
    merges, members = merge_tree(M)
    clusters = [dict(birth=0.0, leave=[], kids=[], members=members[max(merges)])]
    todo = [(max(merges), 0)]
    while todo:                                   # walk down the tree: real splits or points falling off?
        node, k = todo.pop()
        a, b, level = merges[node]
        big = [x for x in (a, b) if len(members[x]) >= min_size]
        if len(big) == 2:
            for x in big:
                clusters[k]["kids"].append(len(clusters))
                todo.append((x, len(clusters)))
                clusters.append(dict(birth=level, leave=[], kids=[], members=members[x]))
            clusters[k]["leave"] += [level] * (len(members[a]) + len(members[b]))
        else:
            clusters[k]["leave"] += [level] * sum(len(members[x]) for x in (a, b) if x not in big)
            todo += [(x, k) for x in big]
    for c in reversed(clusters):                  # children before parents: keep whichever is more stable
        c["stability"] = sum(level - c["birth"] for level in c["leave"])
        below = sum(clusters[j]["best"] for j in c["kids"])
        c["chosen"] = [c] if c["stability"] >= below and c is not clusters[0] else \
            [x for j in c["kids"] for x in clusters[j]["chosen"]]
        c["best"] = max(c["stability"], below) if c is not clusters[0] else below
    label = np.full(len(M), -1)
    for i, c in enumerate(clusters[0]["chosen"]):
        label[c["members"]], c["id"] = i, i
    return label, clusters


def adjusted_rand(a, b):
    b = np.where(b < 0, -1 - np.arange(len(b)), b)                   # a noise point is a group of its own
    pairs = lambda m: (m * (m - 1) / 2).sum()
    table = np.unique(np.c_[a, b], axis=0, return_counts=True)[1]
    sa, sb = pairs(np.unique(a, return_counts=True)[1]), pairs(np.unique(b, return_counts=True)[1])
    expected = sa * sb / pairs(np.array([len(a)]))
    return (pairs(table) - expected) / ((sa + sb) / 2 - expected)


# --- compute ------------------------------------------------------------
X, truth = make_data(np.random.default_rng(SEED))
D = np.linalg.norm(X[:, None] - X, axis=-1)
core = np.sort(D, axis=1)[:, MIN_PTS - 1]
mutual_reachability = np.maximum(D, np.maximum(core[:, None], core))
order, reach = optics(D, core)
label, clusters = hdbscan(mutual_reachability, MIN_CLUSTER_SIZE)
one_radius = cut(order, reach, core, RADIUS)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["hdb", "cut"], ["reach", "reach"], ["tree", "tree"]], figsize=(9, 9),
                             height_ratios=[1.5, 0.8, 1], layout="constrained")
palette = np.array(["C0", "C1", "C2", "C6", "C4", "C3", "C5", "C7", "0.75"])
colours = lambda lab: palette[np.where(lab < 0, 8, lab % 8)]
for key, lab, name in [("hdb", label, "HDBSCAN"), ("cut", one_radius, f"one radius {RADIUS}")]:
    ax[key].scatter(*X.T, s=12, color=colours(lab))
    ax[key].set(title=f"{name}: {lab.max() + 1} clusters, {(lab < 0).sum()} noise points", aspect="equal")
top = 1.08 * max(reach[np.isfinite(reach)].max(), RADIUS)
ax["reach"].bar(np.arange(len(X)), np.minimum(reach[order], top), 1, color=colours(label[order]))
ax["reach"].axhline(RADIUS, color="k", ls="--", lw=1)
ax["reach"].set(title="OPTICS reachability (colours: HDBSCAN)", xlabel="points in OPTICS order", ylim=(0, top))


def draw_branch(c, centre):
    levels = np.r_[c["birth"], np.sort(c["leave"])]
    half = np.r_[len(c["leave"]), np.arange(len(c["leave"]))[::-1]] / 2      # points still in the cluster
    kept = any(c is x for x in clusters[0]["chosen"])
    ax["tree"].fill_betweenx(levels, centre - half, centre + half, step="post",
                             color=palette[c["id"] % 8] if kept else "0.85", ec="k" if kept else "none")
    x = centre - sum(len(clusters[j]["leave"]) for j in c["kids"]) / 2
    for j in c["kids"]:
        draw_branch(clusters[j], x + len(clusters[j]["leave"]) / 2)
        x += len(clusters[j]["leave"])


draw_branch(clusters[0], len(X) / 2)
ax["tree"].set(title="condensed tree (coloured = kept)", ylabel="density level 1/distance", xticks=[],
               ylim=(0, 1.1 * np.quantile(np.concatenate([c["leave"] for c in clusters]), 0.97)))

print(f"HDBSCAN: {label.max() + 1} clusters, {(label < 0).sum()} noise points")
print("stability of the kept clusters:", ", ".join(f"{c['stability']:.0f}" for c in clusters[0]["chosen"]))
real = truth >= 0
if real.any():
    grid = np.linspace(0.02, 0.6, 117)
    scores = [adjusted_rand(truth[real], cut(order, reach, core, e)[real]) for e in grid]
    print(f"agreement with the truth (ARI): HDBSCAN {adjusted_rand(truth[real], label[real]):.2f}, "
          f"radius {RADIUS}: {adjusted_rand(truth[real], one_radius[real]):.2f}")
    print(f"best single radius: {grid[np.argmax(scores)]:.3f} with ARI {max(scores):.2f}")
plt.show()
