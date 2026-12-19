"""Decision trees: twenty questions learned from data (CART).

Grows a classification tree by always taking the question that leaves the purest groups, draws its
regions and its flowchart, and shows how accuracy changes with the depth.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from scipy.special import entr

# --- knobs (same as on the page) ---------------------------------------
MAX_DEPTH = 3         # 1 to 12
MIN_LEAF = 2          # fewest training points in a leaf, 1 to 30
CRITERION = "gini"    # gini, entropy
DATASET = "moons"     # moons, circles, xor, blobs, spiral
LABEL_NOISE = 0.05    # share of points that get a random label, 0 to 0.3
SEED = 27

CLASSES = 3 if DATASET == "blobs" else 2
rng = np.random.default_rng(SEED)


def make_data(n):
    """The page's toy datasets, all roughly inside [-1, 1]²."""
    y, u = np.arange(n) % CLASSES, rng.uniform(size=n)
    if DATASET == "xor":                       # opposite corners share a class
        X = rng.uniform(-0.9, 0.9, (n, 2))
        X, y, noise = X + 0.05 * np.sign(X), (X[:, 0] * X[:, 1] < 0).astype(int), 0.05
    elif DATASET == "moons":                   # two interleaved half circles
        t, side = np.pi * u, 1 - 2 * y
        X, noise = 0.85 * np.c_[y + side * np.cos(t) - 0.5, 0.5 * y + side * np.sin(t) - 0.25], 0.1
    else:
        radius, angle, noise = {"circles": (np.where(y == 0, 0.8, 0.3), 2 * np.pi * u, 0.08),
                                "blobs": (0.62, 2 * np.pi * y / 3 + 0.5, 0.28),
                                "spiral": (0.1 + 0.8 * u, 3.6 * u + np.pi * y, 0.05)}[DATASET]
        X = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    y = np.where(rng.uniform(size=n) < LABEL_NOISE, rng.integers(0, CLASSES, n), y)
    return X + rng.normal(0, noise, X.shape), y


def impurity(counts):
    """Size of a group times its impurity, from its class counts (last axis)."""
    n = counts.sum(axis=-1)
    p = counts / n[..., None]
    return n * (1 - (p**2).sum(axis=-1) if CRITERION == "gini" else entr(p).sum(axis=-1) / np.log(2))


def grow(X, y, depth=0):
    counts, n = np.bincount(y, minlength=CLASSES), len(y)
    node = {"share": counts / n, "n": n}
    if depth == 12 or n < 2 * MIN_LEAF or counts.max() == n:
        return node
    order = X.argsort(axis=0, kind="stable")
    x = np.take_along_axis(X, order, axis=0)               # each feature in increasing order
    left = np.eye(CLASSES)[y][order].cumsum(axis=0)[:-1]   # class counts left of every possible cut
    cost = impurity(left) + impurity(counts - left)
    n_left = np.arange(1, n)[:, None]
    allowed = (x[1:] > x[:-1]) & (n_left >= MIN_LEAF) & (n - n_left >= MIN_LEAF)
    cost = np.where(allowed, cost, np.inf)
    feature, i = np.unravel_index(cost.T.round(9).argmin(), cost.T.shape)    # rounded: the first of ties
    if cost[i, feature] > impurity(counts) - 1e-9:
        return node                                        # no question makes the groups purer
    cut = x[i:i + 2, feature].mean()
    yes = X[:, feature] <= cut
    return node | {"feature": feature, "cut": cut, "yes": grow(X[yes], y[yes], depth + 1),
                   "no": grow(X[~yes], y[~yes], depth + 1)}


def predict(node, X, depth):
    """Class shares of the leaf that each row reaches, asking at most `depth` questions."""
    if "cut" not in node or depth == 0:
        return np.tile(node["share"], (len(X), 1))
    yes = (X[:, node["feature"]] <= node["cut"])[:, None]
    return np.where(yes, predict(node["yes"], X, depth - 1), predict(node["no"], X, depth - 1))


def leaves(node, depth):
    if "cut" not in node or depth == 0:
        return 1
    return leaves(node["yes"], depth - 1) + leaves(node["no"], depth - 1)


# --- compute ------------------------------------------------------------
X, y = make_data(200)
X_test, y_test = make_data(400)
tree = grow(X, y)         # greedy growth: the tree with max depth d is simply the top d levels of this one
depths = np.arange(1, 13)
train, test = [[np.mean(predict(tree, A, d).argmax(axis=1) == b) for d in depths]
               for A, b in ((X, y), (X_test, y_test))]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "curve"], ["tree", "tree"]], figsize=(10, 8.6), width_ratios=[1.2, 1],
                             height_ratios=[1.4, 1], layout="constrained")
axis = np.linspace(-1.5, 1.5, 300)
p = predict(tree, np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2), MAX_DEPTH)
sure = (p.max(axis=1) * CLASSES - 1) / (CLASSES - 1)
color = np.array([to_rgb(f"C{c}") for c in range(CLASSES)])
ax["map"].imshow(np.c_[p @ color, 0.12 + 0.5 * sure].reshape(300, 300, 4), origin="lower",
                 extent=(-1.5, 1.5) * 2)
for c in range(CLASSES):
    ax["map"].scatter(*X[y == c].T, s=16, color=f"C{c}", edgecolor="white", lw=0.5, zorder=3,
                      label=f"class {'ABC'[c]}")


def draw(node, box, x, width, level=0):
    """Adds one node to the flowchart and, unless it is a leaf, its cut to the map."""
    is_leaf = "cut" not in node or level == MAX_DEPTH
    if level <= 4:                                         # the flowchart shows the top levels only
        text = f"n = {node['n']}" if is_leaf else f"{'xy'[node['feature']]} ≤ {node['cut']:.2f}"
        ax["tree"].text(x, -level + 0.1, text, ha="center", va="bottom", fontsize=9 if width > 0.1 else 6.5)
        left = x - 0.4 * width
        for c, share in enumerate(node["share"]):
            ax["tree"].barh(-level, 0.8 * width * share, 0.14, left=left, color=f"C{c}")
            left += 0.8 * width * share
    if is_leaf:
        return
    f, cut = node["feature"], node["cut"]
    line = ([cut, cut], box[1]) if f == 0 else (box[0], [cut, cut])            # box = [x range, y range]
    ax["map"].plot(*line, color="k", lw=max(0.8, 2.6 - 0.4 * level))
    for child, side, end in ((node["yes"], -1, 1), (node["no"], 1, 0)):
        if level < 4:
            ax["tree"].plot([x, x + side * width / 4], [-level - 0.09, -level - 0.68], color="0.7", lw=1)
        child_box = [list(edges) for edges in box]
        child_box[f][end] = cut
        draw(child, child_box, x + side * width / 4, width / 2, level + 1)


draw(tree, [(-1.5, 1.5), (-1.5, 1.5)], 0.5, 1)
ax["map"].grid(False)
ax["map"].set(title=f"prediction and cuts, max depth {MAX_DEPTH}", xlabel="x", ylabel="y")
ax["map"].legend(loc="upper right", ncols=CLASSES, frameon=True, framealpha=0.8, edgecolor="none")
ax["tree"].set(title="the tree (left = yes, right = no; bar = class mix)", xlim=(0, 1), ylim=(None, 0.5))
ax["tree"].axis("off")
ax["curve"].plot(depths, np.c_[train, test], "o-", ms=4, label=["training points", "new points"])
ax["curve"].axvline(MAX_DEPTH, color="0.5", ls=":")
ax["curve"].set(title="accuracy for every max depth", xlabel="max depth", ylim=(None, 1.01))
ax["curve"].legend(loc="lower right")

print(f"{DATASET}, {CRITERION}, max depth {MAX_DEPTH}, at least {MIN_LEAF} points per leaf")
for d in sorted({MAX_DEPTH, 12}):
    print(f"max depth {d:<3} {leaves(tree, d):>3} leaves, accuracy {train[d - 1]:.1%} training,"
          f" {test[d - 1]:.1%} test")
plt.show()
