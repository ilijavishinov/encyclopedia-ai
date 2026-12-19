"""k-nearest neighbours: classify a point by asking the training points around it.

Colours the plane by the vote of the k nearest points, shows the vote for one query point, and
compares the accuracy on seen points with the accuracy on points left out of the vote.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

# --- knobs (same as on the page) ---------------------------------------
K = 5                 # neighbours that vote, 1 to 40
METRIC = "euclidean"  # manhattan (L1), euclidean (L2), chebyshev (L-infinity)
WEIGHTS = "uniform"   # uniform, distance (vote = 1 / distance)
DATASET = "blobs"     # blobs, moons, xor, spiral
QUERY = (0.1, 0.1)    # on the page: the mouse position
SEED = 12


def make_data(rng):
    """The page's toy datasets, all roughly inside [-1, 1]²."""
    if DATASET == "blobs":                      # three round clouds on a circle
        y = np.arange(90) % 3
        angle = 2 * np.pi * y / 3 + 0.5
        return 0.62 * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.25, (90, 2)), y
    if DATASET == "moons":                      # two interleaved half circles
        y = np.arange(120) % 2
        t, side = np.pi * rng.uniform(size=120), 1 - 2 * y
        X = np.c_[y + side * np.cos(t) - 0.5, 0.5 * y + side * np.sin(t) - 0.25] * 0.85
        return X + rng.normal(0, 0.12, X.shape), y
    if DATASET == "xor":                        # opposite corners share a class
        X = rng.uniform(-0.9, 0.9, (120, 2))
        return X + 0.05 * np.sign(X) + rng.normal(0, 0.05, X.shape), (X[:, 0] * X[:, 1] < 0).astype(int)
    y, t = np.arange(160) % 2, rng.uniform(size=160)   # two spiral arms
    radius, angle = 0.1 + 0.8 * t, 3.6 * t + np.pi * y
    return radius[:, None] * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.05, (160, 2)), y


def distances(A, B):
    """Distance between every row of A and every row of B."""
    gap = np.abs(A[:, None, :] - B[None, :, :])
    if METRIC == "manhattan":
        return gap.sum(axis=2)
    if METRIC == "chebyshev":
        return gap.max(axis=2)
    return np.sqrt((gap**2).sum(axis=2))


def vote(D, k):
    """Share of the votes for each class, given the distances D (queries x training points)."""
    nearest = D.argsort(axis=1, kind="stable")[:, :k]
    d = np.take_along_axis(D, nearest, axis=1)
    weight = 1 / (d + 1e-6) if WEIGHTS == "distance" else np.ones_like(d)
    votes = np.stack([(weight * (y[nearest] == c)).sum(axis=1) for c in range(y.max() + 1)], axis=1)
    return votes / votes.sum(axis=1, keepdims=True)


# --- compute ------------------------------------------------------------
X, y = make_data(np.random.default_rng(SEED))
seen = distances(X, X)
left_out = seen + np.diag(np.full(len(X), np.inf))     # a point may not vote for itself
ks = np.arange(1, 41)
train = [np.mean(vote(seen, k).argmax(axis=1) == y) for k in ks]
honest = [np.mean(vote(left_out, k).argmax(axis=1) == y) for k in ks]

axis = np.linspace(-1.3, 1.3, 180)
plane = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
query = np.array([QUERY])
to_query = distances(query, X)[0]
neighbours = to_query.argsort()[:K]
share = vote(to_query[None], K)[0]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.6), width_ratios=[1.25, 1], layout="constrained")
classes = range(y.max() + 1)
palette = np.array([to_rgb(f"C{c}") for c in classes])
p = vote(distances(plane, X), K)
sure = (p.max(axis=1) - 1 / len(classes)) / (1 - 1 / len(classes))   # 0: a tie, 1: all votes for one class
left.imshow(np.c_[p @ palette, 0.12 + 0.45 * sure].reshape(180, 180, 4), origin="lower",
            extent=(-1.3, 1.3) * 2)
for i in neighbours:
    left.plot(*zip(QUERY, X[i]), color="k", lw=1, alpha=0.6)
for c in classes:
    left.scatter(*X[y == c].T, s=26, color=f"C{c}", edgecolor="white", lw=0.6, zorder=3,
                 label=f"class {'ABC'[c]}")
left.plot(*QUERY, "X", color="k", mec="white", ms=12, label="query point")
left.grid(False)
left.set_title(f"prediction everywhere, k = {K} (paler = less sure)")
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncols=4)

right.plot(ks, train, "o-", ms=3, color="C0", label="training points (may vote for themselves)")
right.plot(ks, honest, "o-", ms=3, color="C1", label="leave-one-out")
right.axvline(K, color="0.5", ls=":", label=f"k = {K}")
right.set(title="accuracy for every k", xlabel="k", ylim=(min(train + honest) - 0.06, 1.01))
right.legend(loc="lower right")

print(f"{DATASET}: {len(X)} points, k = {K}, {METRIC} distance, {WEIGHTS} votes")
print(f"training accuracy        {train[K - 1]:.1%}")
print(f"leave-one-out accuracy   {honest[K - 1]:.1%}   (k = 1: {honest[0]:.1%}, k = 40: {honest[-1]:.1%})")
print(f"query {QUERY}         " + ", ".join(f"{'ABC'[c]} {s:.0%}" for c, s in enumerate(share)))
plt.show()
