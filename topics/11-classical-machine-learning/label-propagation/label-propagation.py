"""Label propagation: semi-supervised learning on a graph.

Connects each point to its nearest neighbours and lets a handful of known labels
spread along the edges. Compares the result with "copy the nearest labelled point".
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# --- knobs (same as on the page) ---------------------------------------
DATASET = "moons"    # moons, circles, spiral
LABELED = 2          # labelled points per class
K = 8                # neighbours per point
SIGMA = 0.15         # kernel width
ITERATIONS = 400
SEED = 1
N = 360


def make_data(rng):
    y = np.arange(N) % 2
    t = rng.random(N)
    if DATASET == "moons":
        angle, sign = np.pi * t, 1 - 2 * y                  # the second moon is the first one, turned by 180°
        X = 0.85 * np.c_[sign * (np.cos(angle) - 0.5), sign * (np.sin(angle) - 0.25)]
        noise = 0.1
    elif DATASET == "circles":
        radius, angle, noise = np.where(y == 0, 0.8, 0.3), 2 * np.pi * t, 0.06
        X = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    else:
        radius, angle, noise = 0.1 + 0.8 * t, 3.6 * t + np.pi * y, 0.04
        X = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    return X + rng.normal(0, noise, X.shape), y


def knn_graph(X, k, sigma):
    """Symmetric weights: i and j are linked if either one is among the k nearest of the other."""
    d2 = ((X[:, None] - X) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)                            # a point is not its own neighbour
    nearest = d2.argsort(1)[:, :k]
    linked = np.zeros_like(d2, bool)
    np.put_along_axis(linked, nearest, True, axis=1)
    return np.where(linked | linked.T, np.exp(-d2 / (2 * sigma**2)), 0)


def propagate(W, F, labeled, iterations):
    """Each point takes the weighted average of its neighbours' scores. Labelled points stay fixed."""
    degree = W.sum(1, keepdims=True)
    P = np.divide(W, degree, out=np.zeros_like(W), where=degree > 0)
    history = [F]
    for _ in range(iterations):
        new = np.where(degree > 0, P @ F, F)                # an isolated point keeps its scores
        F = np.where(labeled[:, None], history[0], new)     # clamping
        history.append(F)
    return history


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X, y = make_data(rng)
labeled = np.zeros(N, bool)
for c in (0, 1):
    labeled[rng.choice(np.flatnonzero(y == c), LABELED, replace=False)] = True

W = knn_graph(X, K, SIGMA)
start = np.where(labeled[:, None], np.eye(2)[y], 0.5)       # one-hot labels; 50/50 for the unknown points
history = propagate(W, start, labeled, ITERATIONS)

unknown = ~labeled
accuracy = [np.mean((F[:, 1] > F[:, 0])[unknown] == y[unknown]) for F in history]
undecided = [np.mean(abs(F[:, 0] - F[:, 1])[unknown] < 1e-6) for F in history]
to_labeled = ((X[:, None] - X[labeled]) ** 2).sum(-1)
copied = y[labeled][to_labeled.argmin(1)]                   # the simple rival: label of the nearest labelled point
accuracy_copied = np.mean(copied[unknown] == y[unknown])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["start", "early", "end"], ["copied", "curve", "curve"]],
                             figsize=(10, 6.8), layout="constrained")
blend = LinearSegmentedColormap.from_list("labels", ["C0", "0.85", "C1"])
early = min(6, ITERATIONS)


def scatter(a, share_b, title):
    a.scatter(*X[unknown].T, c=share_b[unknown], cmap=blend, vmin=0.2, vmax=0.8, s=13, zorder=2)
    a.scatter(*X[labeled].T, c=y[labeled], cmap=blend, vmin=0, vmax=1, s=75, edgecolor="k", lw=1.6, zorder=3)
    a.set(title=title, aspect="equal", xticks=[], yticks=[])
    a.grid(False)


i, j = np.nonzero(np.triu(W))
for name in ("start", "early", "end"):
    ax[name].plot(np.c_[X[i, 0], X[j, 0]].T, np.c_[X[i, 1], X[j, 1]].T, color="0.8", lw=0.5, zorder=1)
scatter(ax["start"], start[:, 1], f"{labeled.sum()} labels (ringed) and the graph")
scatter(ax["early"], history[early][:, 1], f"after {early} iterations: {accuracy[early]:.1%}")
scatter(ax["end"], history[-1][:, 1], f"after {ITERATIONS} iterations: {accuracy[-1]:.1%}")
scatter(ax["copied"], copied.astype(float), f"nearest labelled point: {accuracy_copied:.1%}")
ax["curve"].plot(accuracy, label="label propagation: accuracy")
ax["curve"].plot(undecided, color="0.6", label="still undecided")
ax["curve"].axhline(accuracy_copied, color="C1", ls="--", label="nearest labelled point: accuracy")
ax["curve"].set(xscale="symlog", xlim=(0, ITERATIONS), ylim=(-0.02, 1.02), xlabel="iteration",
                ylabel="share of unlabelled points")
ax["curve"].legend(loc="center right")

crossing = y[i] != y[j]
for step in (early, ITERATIONS):
    print(f"{step:>3} iterations: label propagation {accuracy[step]:.1%} correct, {undecided[step]:.0%} still undecided")
print(f"nearest labelled point: {accuracy_copied:.1%} correct")
print(f"graph: {len(i)} edges, {crossing.mean():.1%} of them join the two classes")
plt.show()
