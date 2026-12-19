"""DBSCAN: clusters as crowded regions, everything else is noise.

Finds core points, chains them into clusters by flood fill, draws the k-distance
plot that helps to choose the radius, and shows how the result depends on it.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "moons"    # moons, circles, density
EPS = 0.16           # radius of the neighbourhood
MIN_PTS = 5          # neighbours (including the point itself) that make a core point
SEED = 1


def make_data(rng):
    if DATASET == "density":                           # two dense groups side by side and a sparse one
        groups = [(120, [-0.65, 0.45], 0.06), (120, [-0.25, 0.45], 0.06), (80, [0.35, -0.4], 0.3)]
        return np.vstack([rng.normal(centre, sd, (n, 2)) for n, centre, sd in groups])
    second, t = np.arange(300) % 2, rng.random(300)
    if DATASET == "moons":
        sign, noise, box = 1 - 2 * second, 0.07, [1.2, 0.9]
        shape = 0.85 * np.c_[sign * (np.cos(np.pi * t) - 0.5), sign * (np.sin(np.pi * t) - 0.25)]
    else:
        radius, noise, box = np.where(second, 0.3, 0.8), 0.04, [1.2, 1.2]
        shape = np.c_[radius * np.cos(2 * np.pi * t), radius * np.sin(2 * np.pi * t)]
    scattered = rng.uniform(-1, 1, (35, 2)) * box
    return np.vstack([shape + rng.normal(0, noise, (300, 2)), scattered])


def dbscan(D, eps, min_pts):
    """Labels (-1 = noise) and core flags, from the matrix of distances."""
    neighbours = D <= eps
    core = neighbours.sum(1) >= min_pts
    labels = np.full(len(D), -1)
    cluster = 0
    for i in np.flatnonzero(core):
        if labels[i] >= 0:
            continue
        labels[i] = cluster
        queue = [i]
        while queue:                                   # flood fill from an unvisited core point
            p = queue.pop()
            if core[p]:                                # border points join, but do not spread further
                new = np.flatnonzero(neighbours[p] & (labels < 0))
                labels[new] = cluster
                queue.extend(new)
        cluster += 1
    return labels, core


# --- compute ------------------------------------------------------------
X = make_data(np.random.default_rng(SEED))
D = np.linalg.norm(X[:, None] - X, axis=-1)
labels, core = dbscan(D, EPS, MIN_PTS)
noise, border = labels < 0, (labels >= 0) & ~core
k_distance = np.sort(np.sort(D, axis=1)[:, MIN_PTS - 1])       # column 0 is the point itself

radii = np.linspace(0.02, 0.5, 97)
sweep = [dbscan(D, eps, MIN_PTS)[0] for eps in radii]
clusters_at = [s.max() + 1 for s in sweep]
noise_at = [np.mean(s < 0) for s in sweep]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "kdist"], ["data", "clusters"], ["data", "noise"]], figsize=(10, 6.6),
                             width_ratios=[1.35, 1], layout="constrained")
colours = np.array([f"C{c % 8}" for c in labels])
ax["data"].scatter(*X[noise].T, s=22, marker="x", lw=1, color="0.5", label=f"noise ({noise.sum()})")
ax["data"].scatter(*X[border].T, s=20, facecolor="white", edgecolor=colours[border], lw=1.2)
ax["data"].scatter(*X[core].T, s=20, color=colours[core])
ax["data"].scatter([], [], s=20, facecolor="white", edgecolor="C0", lw=1.2, label=f"border points ({border.sum()})")
ax["data"].scatter([], [], s=20, color="C0", label=f"core points ({core.sum()}), colour = cluster")
example = X[core][0] if core.any() else X[0]
ax["data"].add_patch(plt.Circle(example, EPS, fill=False, color="k", lw=1.2, zorder=5))
ax["data"].set_title(f"{labels.max() + 1} clusters with ε = {EPS} (black circle), minPts = {MIN_PTS}")
ax["data"].set_aspect("equal")
ax["data"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=3)

ax["kdist"].plot(k_distance)
ax["kdist"].axhline(EPS, color="C1", ls="--", label=f"ε = {EPS}")
ax["kdist"].set(title=f"distance to neighbour number {MIN_PTS - 1}, sorted", xlabel="points", ylabel="distance",
                ylim=(0, None))
ax["kdist"].legend(loc="upper left")
for key, values, title in [("clusters", clusters_at, "number of clusters for other values of ε"),
                           ("noise", noise_at, "share of points called noise")]:
    ax[key].plot(radii, values)
    ax[key].axvline(EPS, color="C1", ls="--")
    ax[key].set(title=title, ylim=(0, None))
ax["noise"].set(xlabel="ε")
ax["clusters"].sharex(ax["noise"])

print(f"clusters       {labels.max() + 1}, sizes {np.bincount(labels[~noise], minlength=1).tolist()}")
print(f"core points    {core.sum()}")
print(f"border points  {border.sum()}")
print(f"noise          {noise.sum()}")
plt.show()
