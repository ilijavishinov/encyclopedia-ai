"""Extremely randomized trees (Extra-Trees) against a random forest.

Both average many regression trees. The random forest searches the best cut on a bootstrap
sample; extra-trees draw one random cut per candidate feature on the full data.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 5                 # features tried per node
IRRELEVANT = 4        # features that have nothing to do with y
N_MIN = 5             # rows needed to split a node
TREES = 100           # trees in the picture
NOISE = 0.3
SEED = 2
N = 100               # training rows
REPEATS = 15          # training sets for the bias/variance estimate (60 on the page)
REPEAT_TREES = 25     # trees per forest in that estimate (40 on the page)

P = 1 + IRRELEVANT
K = min(K, P)
rng = np.random.default_rng(SEED)
f = lambda x: np.sin(7 * x) * (1 - 0.4 * x)


def make_data():
    X = rng.uniform(size=(N, P))
    return X, f(X[:, 0]) + rng.normal(0, NOISE, N)


def grow(X, y, k, best):
    """A tree is either a number (leaf) or (feature, cut, left tree, right tree)."""
    n = len(y)
    if n < max(N_MIN, 2):
        return y.mean()
    features = rng.choice(P, k, replace=False)
    V = X[:, features]
    if best:                                   # CART: score all n-1 cuts of every candidate feature
        order = V.argsort(axis=0)
        n_left = np.arange(1, n)[:, None]
        sum_left = y[order].cumsum(axis=0)[:-1]
    else:                                      # extra-tree: one uniform cut per candidate feature
        low, high = V.min(axis=0), V.max(axis=0)
        cuts = low + (high - low) * rng.uniform(size=k)
        goes_left = V <= cuts
        n_left = goes_left.sum(axis=0)[None]
        sum_left = (y @ goes_left)[None]
        n_left = np.where(n_left == n, 0, n_left)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = sum_left**2 / n_left + (y.sum() - sum_left) ** 2 / (n - n_left)
    score = np.where(n_left == 0, -1, score)   # a cut with an empty side is no cut
    if best:                                   # no cut between two equal values (bootstrap copies)
        s = np.take_along_axis(V, order, axis=0)
        score = np.where(s[1:] == s[:-1], -1, score)
    counter[0] += (score >= 0).sum()
    i, j = np.unravel_index(score.argmax(), score.shape)
    if score[i, j] < 0:
        return y.mean()
    cut = (s[i, j] + s[i + 1, j]) / 2 if best else cuts[j]
    left = V[:, j] <= cut
    return features[j], cut, grow(X[left], y[left], k, best), grow(X[~left], y[~left], k, best)


def predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    feature, cut, low, high = tree
    left = X[:, feature] <= cut
    out = np.empty(len(X))
    out[left], out[~left] = predict(low, X[left]), predict(high, X[~left])
    return out


def forest(X, y, trees, k, best):
    rows = [rng.integers(0, N, N) if best else np.arange(N) for _ in range(trees)]
    return [grow(X[r], y[r], k, best) for r in rows]


# --- one training set -----------------------------------------------------
X, y = make_data()
fits, work, counter = {}, {}, [0]
METHODS = {"extra-trees": (False, "C0"), "random forest": (True, "C1")}
for name, (best, _) in METHODS.items():
    counter[0] = 0
    fits[name] = forest(X, y, TREES, K, best)
    work[name] = counter[0] / TREES            # cuts scored per tree

# --- many training sets: bias and variance ----------------------------------
tries = sorted({1, (P + 1) // 2, K, P})
X_test = rng.uniform(size=(80, P))
single = {(name, k): [] for name in METHODS for k in tries}
average = {key: [] for key in single}
for _ in range(REPEATS):
    Xr, yr = make_data()
    for name, k in single:
        trees = forest(Xr, yr, REPEAT_TREES, k, best=METHODS[name][0])
        predictions = np.array([predict(t, X_test) for t in trees])
        single[name, k].append(predictions[0])
        average[name, k].append(predictions.mean(axis=0))


def bias_variance(key):
    """Squared bias and variance of the forest, variance of one tree, correlation between two trees."""
    runs = np.array(average[key])
    variance = runs.var(axis=0, ddof=1).mean()
    bias2 = np.mean((runs.mean(axis=0) - f(X_test[:, 0])) ** 2) - variance / REPEATS
    one = np.var(single[key], axis=0, ddof=1).mean()
    rho = (variance - one / REPEAT_TREES) / (one * (1 - 1 / REPEAT_TREES))
    return max(bias2, 0), variance, one, rho


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8.5, 9), height_ratios=[1.4, 1, 1], layout="constrained")
grid = np.full((401, P), 0.5)                  # the irrelevant features are held at 0.5
grid[:, 0] = np.linspace(0, 1, 401)
ax[0].scatter(X[:, 0], y, s=9, color="0.6", label="training rows")
ax[0].plot(grid[:, 0], f(grid[:, 0]), "k--", label="true function")
for name, (best, color) in METHODS.items():
    ax[0].plot(grid[:, 0], np.mean([predict(t, grid) for t in fits[name]], axis=0), color, label=name)
    root_cuts = [t[1] for t in fits[name] if isinstance(t, tuple) and t[0] == 0]
    share, edges = np.histogram(root_cuts, 25, (0, 1))
    ax[1].bar(edges[:-1] + (0.029 if best else 0.011), share / TREES, 0.017, color=color, label=name)
    for i, k in enumerate(tries):
        bias2, variance, *_ = bias_variance((name, k))
        where = i + (0.2 if best else -0.2)
        labels = (f"{name}: bias²", "+ variance") if i == 0 else (None, None)
        ax[2].bar(where, bias2, 0.34, color=color, label=labels[0])
        ax[2].bar(where, variance, 0.34, bottom=bias2, color=color, alpha=0.4, label=labels[1])
ax[0].set(title="one training set", xlabel="x₁, the only feature that matters", ylabel="y")
ax[0].legend(ncols=2)
ax[1].set(title="where the trees cut x₁ at the root", xlabel="position of the first cut",
          ylabel="share of trees", xlim=(0, 1))
ax[1].legend()
ax[2].set(title="error against the truth", xticks=range(len(tries)), xticklabels=[f"K = {k}" for k in tries])
ax[2].legend()

for name in METHODS:
    bias2, variance, one, rho = bias_variance((name, K))
    print(f"{name:<14} error {bias2 + variance:.3f} = bias² {bias2:.3f} + variance {variance:.3f};"
          f" one tree: variance {one:.3f}, correlation {rho:.2f}; {work[name]:.0f} cuts scored per tree")
plt.show()
