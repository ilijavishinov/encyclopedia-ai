"""Random forest: many deep trees that make different mistakes.

Each tree is grown on its own bootstrap sample and looks at a random feature at every split.
Averaging the trees cancels most of their mistakes.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

# --- knobs (same as on the page) ---------------------------------------
TREES = 30           # trees in the forest, 1 to 100
MAX_DEPTH = 10       # 1 to 14
MAX_FEATURES = 1     # features tried per split: 1 (random forest), 2 (plain bagging)
BOOTSTRAP = True     # False: every tree sees the same data
NOISE = 0.2          # 0 to 0.4
SEED = 43

rng = np.random.default_rng(SEED)


def moons(n):
    """Two interleaved half circles."""
    y = np.arange(n) % 2
    t, side = np.pi * rng.uniform(size=n), 1 - 2 * y
    X = 0.85 * np.c_[y + side * np.cos(t) - 0.5, 0.5 * y + side * np.sin(t) - 0.25]
    return X + rng.normal(0, NOISE, X.shape), y


def gini(ones, n):
    """Gini impurity times the group size, for `ones` points of class 1 among n."""
    return 2 * ones * (n - ones) / n


def grow(X, y, depth=0):
    """A tree is either the share of class 1 (leaf) or (feature, cut, left tree, right tree)."""
    n = len(y)
    if depth == MAX_DEPTH or y.min() == y.max():
        return y.mean()
    best = (gini(y.sum(), n) - 1e-9,)                  # a split must do better than this
    for f in sorted(rng.permutation(2)[:MAX_FEATURES]):
        order = X[:, f].argsort(kind="stable")
        x, ones, n_left = X[order, f], y[order].cumsum()[:-1], np.arange(1, n)
        cost = gini(ones, n_left) + gini(y.sum() - ones, n - n_left)
        cost = np.where(x[1:] > x[:-1], cost, np.inf)  # no cut between two copies of a point
        i = cost.round(9).argmin()
        if cost[i] < best[0] - 1e-9:
            best = cost[i], f, (x[i] + x[i + 1]) / 2
    if len(best) == 1:
        return y.mean()
    _, f, cut = best
    left = X[:, f] <= cut
    return f, cut, grow(X[left], y[left], depth + 1), grow(X[~left], y[~left], depth + 1)


def predict(tree, X):
    """Share of class 1 in the leaf that each row reaches."""
    if not isinstance(tree, tuple):
        return np.full(len(X), float(tree))
    f, cut, low, high = tree
    return np.where(X[:, f] <= cut, predict(low, X), predict(high, X))


# --- grow 100 trees -------------------------------------------------------
X, y = moons(220)
X_test, y_test = moons(500)
n = len(y)
rows = [rng.integers(0, n, n) if BOOTSTRAP else np.arange(n) for _ in range(100)]
forest = [grow(X[r], y[r]) for r in rows]


def average(X):
    """Prediction of the first 1, 2, ..., 100 trees together (trees x points)."""
    votes = np.array([predict(tree, X) for tree in forest])
    return votes.cumsum(axis=0) / np.arange(1, 101)[:, None]


test = ((average(X_test) > 0.5) == y_test).mean(axis=1)
train = ((average(X) > 0.5) == y).mean(axis=1)

# out-of-bag: judge each point only by the trees that did not see it
unseen = np.array([~np.isin(np.arange(n), r) for r in rows])
votes = np.where(unseen, [predict(tree, X) for tree in forest], 0).cumsum(axis=0)
judges = unseen.cumsum(axis=0)
share = np.divide(votes, judges, out=np.full(votes.shape, np.nan), where=judges > 0)
oob = [np.mean((s > 0.5)[j > 0] == y[j > 0]) if j.any() else np.nan for s, j in zip(share, judges)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["one", "all"], ["curve", "curve"]], figsize=(10, 7.4), height_ratios=[1.35, 1],
                             layout="constrained")
gx, gy = np.linspace(-1.4, 1.4, 200), np.linspace(-1.1, 1.1, 160)
p = average(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2))
for key, values, title in [("one", p[0], "one deep tree"),
                           ("all", p[TREES - 1], f"average of {TREES} trees (pale = they disagree)")]:
    color = np.outer(1 - values, to_rgb("C0")) + np.outer(values, to_rgb("C1"))
    ax[key].imshow(np.c_[color, 0.1 + 0.6 * np.abs(2 * values - 1)].reshape(160, 200, 4), origin="lower",
                   extent=(-1.4, 1.4, -1.1, 1.1))
    for c in (0, 1):
        ax[key].scatter(*X[y == c].T, s=12, color=f"C{c}", edgecolor="white", lw=0.4,
                        label=f"class {'AB'[c]}")
    ax[key].set(title=title, xticks=[], yticks=[], xlim=(-1.4, 1.4), ylim=(-1.1, 1.1))
ax["one"].legend(loc="upper right")
count = np.arange(1, 101)
ax["curve"].plot(count, test, color="C2", lw=2.2, label="new points")
if BOOTSTRAP:
    ax["curve"].plot(count, oob, color="C6", lw=1.3, label="out-of-bag estimate (no test data needed)")
ax["curve"].axhline(test[0], color="0.5", ls="--", lw=1.2, label="first tree alone")
ax["curve"].plot(TREES, test[TREES - 1], "o", color="C2", mec="k", ms=8)
ax["curve"].set(title="accuracy and number of trees", xlabel="number of trees", xlim=(0, 101))
ax["curve"].legend(loc="lower right")

print(f"test accuracy, 1 tree      {test[0]:.1%}")
print(f"test accuracy, {f'{TREES} trees':<10}  {test[TREES - 1]:.1%}   (100 trees: {test[-1]:.1%})")
print(f"out-of-bag accuracy        {f'{oob[TREES - 1]:.1%}' if BOOTSTRAP else 'needs bootstrap samples'}")
print(f"training accuracy          {train[TREES - 1]:.1%}")
print(f"rows missing in a sample   {unseen.mean():.1%}")
plt.show()
