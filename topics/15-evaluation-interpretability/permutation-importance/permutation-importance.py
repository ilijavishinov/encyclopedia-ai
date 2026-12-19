"""Permutation feature importance.

Trains a model on simulated rents, then shuffles one column at a time and measures
how much worse the same model predicts. Compares this with training again without the column.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "forest"     # forest, tree (fully grown, overfits), linear
MEASURE_ON = "test"  # test, training
SHUFFLE = "plain"    # plain, conditional (keeps the link between size and rooms)
RHO = 0.86           # correlation of size and rooms
K = 8                # shuffles per column
SHOW = "size"        # feature shown in the two scatter plots
SEED = 4

FEATURES = ["size", "rooms", "distance", "age", "random no."]
N = 300
rng = np.random.default_rng(SEED)


def make_data():
    """Rent: straight-line effects of size, rooms and distance, a U for age, nothing for the last column."""
    X = rng.normal(size=(N, 5))
    X[:, 1] = RHO * X[:, 0] + np.sqrt(1 - RHO**2) * X[:, 1]
    y = 12 + 1.5 * X[:, 0] + 1.0 * X[:, 1] - 1.2 * X[:, 2] + 0.8 * (X[:, 3] ** 2 - 1) + rng.normal(size=N)
    return X, y


def grow(X, y, min_leaf, n_try):
    """Regression tree as nested tuples (feature, threshold, left, right); a leaf is just a number."""
    n, best = len(y), (-np.inf,)
    if n >= 2 * min_leaf and np.ptp(y) > 0:
        left_n = np.arange(min_leaf, n - min_leaf + 1)            # rows that go left for every possible cut
        for j in rng.permutation(X.shape[1])[:n_try]:
            order = np.argsort(X[:, j])
            xs, sums = X[order, j], np.r_[0, np.cumsum(y[order])]
            left = sums[left_n]
            # the cut with the smallest squared error is the one with the largest value of this score
            score = left**2 / left_n + (sums[-1] - left) ** 2 / (n - left_n)
            score[xs[left_n - 1] == xs[left_n]] = -np.inf         # no cut between two equal values
            k = np.argmax(score)
            if score[k] > best[0]:
                best = (score[k], j, (xs[left_n[k] - 1] + xs[left_n[k]]) / 2)
    if len(best) == 1:
        return y.mean()
    _, j, cut = best
    go_left = X[:, j] <= cut
    return j, cut, grow(X[go_left], y[go_left], min_leaf, n_try), grow(X[~go_left], y[~go_left], min_leaf,
                                                                       n_try)


def predict_tree(node, X):
    if not isinstance(node, tuple):
        return np.full(len(X), node)
    j, cut, left, right = node
    out, go_left = np.empty(len(X)), X[:, j] <= cut
    out[go_left], out[~go_left] = predict_tree(left, X[go_left]), predict_tree(right, X[~go_left])
    return out


def train(X, y):
    """Returns a prediction function."""
    if MODEL == "linear":
        w = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]
        return lambda Z: w[0] + Z @ w[1:]
    if MODEL == "tree":
        trees = [grow(X, y, min_leaf=1, n_try=X.shape[1])]
    else:
        samples = [rng.integers(0, len(y), len(y)) for _ in range(25)]
        trees = [grow(X[s], y[s], min_leaf=3, n_try=3) for s in samples]
    return lambda Z: np.mean([predict_tree(t, Z) for t in trees], axis=0)


def shuffle_column(X, j):
    Z, order = X.copy(), rng.permutation(len(X))
    if SHUFFLE == "conditional" and j < 2:      # shuffle only what the partner column cannot predict
        slope, start = np.polyfit(X[:, 1 - j], X[:, j], 1)
        expected = start + slope * X[:, 1 - j]
        Z[:, j] = expected + (X[:, j] - expected)[order]
    else:
        Z[:, j] = X[order, j]
    return Z


def mse(f, X, y):
    return np.mean((f(X) - y) ** 2)


# --- compute ------------------------------------------------------------
X, y = make_data()
X_test, y_test = make_data()
f = train(X, y)
X_eval, y_eval = (X_test, y_test) if MEASURE_ON == "test" else (X, y)
baseline = mse(f, X_eval, y_eval)
importance = np.array([[mse(f, shuffle_column(X_eval, j),
                            y_eval) - baseline for _ in range(K)] for j in range(5)])
refit = []
for j in range(5):
    keep = np.delete(np.arange(5), j)
    refit.append(mse(train(X[:, keep], y), X_test[:, keep], y_test) - mse(f, X_test, y_test))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["bars", "bars"], ["pred", "rows"]], figsize=(9, 7), layout="constrained")
rows = np.arange(5)
ax["bars"].barh(rows, importance.mean(1), 0.6, label="permutation importance (mean)")
ax["bars"].plot(importance.ravel(), np.repeat(rows, K) + np.tile(np.linspace(-0.2, 0.2, K), 5), "k.", ms=3,
                label="single shuffles")
ax["bars"].vlines(refit, rows - 0.4, rows + 0.4, color="C1", lw=4,
                  label="refit without the column (test data)")
ax["bars"].set(yticks=rows, yticklabels=FEATURES, xlabel="increase in mean squared error",
               title=f"{MODEL}, measured on {MEASURE_ON} data")
ax["bars"].invert_yaxis()
ax["bars"].legend()

j = FEATURES.index(SHOW)
partner, Z = (1 if j == 0 else 0), shuffle_column(X_eval, j)
for data, color, name in [(Z, "C1", f"{SHOW} shuffled"), (X_eval, "C0", "original rows")]:
    ax["pred"].scatter(f(data), y_eval, s=9, alpha=0.6, color=color, label=name)
    ax["rows"].scatter(data[:, j], data[:, partner], s=9, alpha=0.6, color=color, label=name)
ax["pred"].axline((12, 12), slope=1, color="0.6", ls="--")
ax["pred"].set(xlabel="predicted rent", ylabel="true rent", title="predictions before and after")
ax["pred"].legend()
ax["rows"].set(xlabel=SHOW, ylabel=FEATURES[partner], title="rows the model is asked about")

print(f"baseline error {baseline:.2f}")
print("feature       shuffled   spread    refit without it")
for name, values, r in zip(FEATURES, importance, refit):
    print(f"{name:<12} {values.mean():>9.2f} {values.std(ddof=1) if K > 1 else np.nan:>8.2f} {r:>19.2f}")
if MODEL == "linear":
    w = np.linalg.lstsq(np.c_[np.ones(N), X], y, rcond=None)[0][1:]
    print("formula 2·β²·Var(x):", np.round(2 * w**2 * X_eval.var(0), 2))
plt.show()
