"""AutoML in miniature: search over preprocessing, model and settings at once.

Trains a pool of random pipelines from five model families, then compares random search,
successive halving and an ensemble, and shows why the winning score is too good to be true.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "moons"            # moons, circles, xor
VALIDATION_POINTS = 60    # try 20 and 400
BUDGET = 36               # full trainings in the search that is shown
SEED = 1
POOL, TRAIN, EXTRA, REPEATS = 120, 160, 1500, 60
ROUNDS = [18, 53, 160]    # training points in the three rounds of successive halving
UNIT = 30                 # the second feature is measured in a much larger unit
rng = np.random.default_rng(SEED)


def make_data(n):
    y = np.arange(n) % 2
    angle, u = np.pi * rng.random(n), rng.uniform(-0.9, 0.9, (n, 2))
    if DATA == "moons":
        X = 0.85 * np.c_[np.where(y, 1 - np.cos(angle), np.cos(angle)) - 0.5,
                         np.where(y, 0.5 - np.sin(angle), np.sin(angle)) - 0.25] + rng.normal(0, 0.2, (n, 2))
    elif DATA == "circles":
        X = np.where(y, 0.3, 0.8)[:, None] * np.c_[np.cos(2 * angle), np.sin(2 * angle)] + rng.normal(0, 0.17, (n, 2))
    else:
        y, X = (u[:, 0] * u[:, 1] < 0).astype(int), u + 0.05 * np.sign(u) + rng.normal(0, 0.16, (n, 2))
    return X * [1, UNIT], y


# --- five model families: fit on (X, y), return the probability of class 1 at Q ---
def square_distances(A, B):
    return ((A[:, None] - B[None])**2).sum(-1)


def knn(X, y, Q, k):
    nearest = np.argsort(square_distances(Q, X), axis=1)[:, :min(k, len(X))]
    return y[nearest].mean(1)


def polynomial(X, y, Q, degree, penalty):
    def terms(Z):
        return np.stack([Z[:, 0]**a * Z[:, 1]**b for a in range(degree + 1) for b in range(degree + 1 - a)], 1)
    F = terms(X)
    w = np.linalg.solve(F.T @ F + (0.1 * penalty * len(X) + 1e-9) * np.eye(F.shape[1]), F.T @ (2 * y - 1))
    return 1 / (1 + np.exp(-np.clip(3 * terms(Q) @ w, -50, 50)))


def rbf(X, y, Q, gamma, penalty):
    w = np.linalg.solve(np.exp(-gamma * square_distances(X, X)) + penalty * np.eye(len(X)), 2 * y - 1)
    return 1 / (1 + np.exp(-3 * np.exp(-gamma * square_distances(Q, X)) @ w))


def tree(X, y, Q, depth, features=2):
    """Grow a tree and send the query points down at the same time."""
    out = np.full(len(Q), y.mean())
    if depth == 0 or y.min() == y.max() or len(Q) == 0:
        return out
    best = (np.inf, None, None)
    for d in rng.permutation(2)[:features]:
        order = np.argsort(X[:, d])
        v, ones = X[order, d], np.cumsum(y[order])[:-1]
        n, total = np.arange(1, len(y)), y.sum()
        gini = ones * (1 - ones / n) + (total - ones) * (1 - (total - ones) / (len(y) - n))
        gini = np.where(v[1:] > v[:-1], gini, np.inf)
        i = np.argmin(gini)
        if gini[i] < best[0]:
            best = (gini[i], d, (v[i] + v[i + 1]) / 2)
    if best[1] is None:
        return out
    _, d, cut = best
    for side, query in [(X[:, d] <= cut, Q[:, d] <= cut), (X[:, d] > cut, Q[:, d] > cut)]:
        out[query] = tree(X[side], y[side], Q[query], depth - 1, features)
    return out


def forest(X, y, Q, depth):
    votes = np.zeros(len(Q))
    for _ in range(10):
        i = rng.integers(len(X), size=len(X))
        votes += tree(X[i], y[i], Q, depth, features=1) / 10
    return votes


def random_pipeline(i):
    """Family, settings (on a log scale where that makes sense), and: scale the features or not."""
    kind = [knn, tree, forest, polynomial, rbf][i % 5]
    settings = {knn: lambda: (int(round(50**rng.random())),), tree: lambda: (rng.integers(1, 13),),
                forest: lambda: (rng.integers(2, 11),),
                polynomial: lambda: (rng.integers(1, 5), 10**rng.uniform(-4, 1)),
                rbf: lambda: (10**rng.uniform(-1.5, 2), 10**rng.uniform(-3, 0.5))}[kind]()
    return kind, settings, rng.random() < 0.5


def run_pipeline(pipeline, n):
    kind, settings, scale = pipeline
    mean, sd = (X[:n].mean(0), X[:n].std(0)) if scale else (0, 1)     # learned from training points only
    return kind((X[:n] - mean) / sd, y[:n], (X_extra - mean) / sd, *settings)


# --- train the whole pool once, at the three training sizes -----------------
X, y = make_data(TRAIN + EXTRA)
order = rng.permutation(TRAIN + EXTRA)
X, y = X[order], y[order]
X_extra, y_extra, X, y = X[TRAIN:], y[TRAIN:], X[:TRAIN], y[:TRAIN]
pipelines = [random_pipeline(i) for i in range(POOL)]
probability = np.array([[run_pipeline(p, n) for n in ROUNDS] for p in pipelines])
correct = (probability > 0.5) == y_extra
true = correct[:, 2].mean(1)                            # "true" accuracy: measured on all the extra points


def search(strategy, budget, rng):
    """Returns the winner, its validation score, the finished pipelines and the validation points."""
    val, order = rng.permutation(EXTRA)[:VALIDATION_POINTS], rng.permutation(POOL)
    if strategy == "random":
        alive = order[:budget]
    else:                                               # halving: three times as many candidates, two early cuts
        alive = order[:3 * budget]
        for r in range(2):
            score = correct[alive, r][:, val].mean(1)
            alive = alive[np.argsort(-score, kind="stable")][:max(1, round(len(alive) / 3))]
    score = correct[alive, 2][:, val].mean(1)
    return alive[np.argmax(score)], score.max(), alive, val


def ensemble(alive, val, rounds=12):
    """Caruana: again and again add the pipeline that helps the validation accuracy most."""
    total = np.zeros(EXTRA)
    for t in range(1, rounds + 1):
        trial = (total + probability[alive, 2]) / t
        miss = abs(trial[:, val] - y_extra[val])
        total = trial[np.argmax((miss < 0.5).mean(1) - 1e-3 * miss.mean(1))] * t
    return np.mean((total / rounds > 0.5) == y_extra)


# --- average over many repeated searches --------------------------------
budgets = [3, 6, 9, 15, 24, 36]
table = np.zeros((4, len(budgets)))
for r in range(REPEATS):
    for j, b in enumerate(budgets):
        w, score, alive, val = search("random", b, np.random.default_rng([SEED, r]))
        h = search("halving", b, np.random.default_rng([SEED, r]))[0]
        table[:, j] += np.array([score, true[w], true[h], ensemble(alive, val)]) / REPEATS

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
winner, score, alive, val = search("random", BUDGET, np.random.default_rng([SEED, 99]))
scores = correct[alive, 2][:, val].mean(1)
scaled = np.array([pipelines[i][2] for i in alive])
for mask, color, label in [(scaled, "C5", "scaled"), (~scaled, "C7", "not scaled")]:
    left.plot(scores[mask], true[alive][mask], "o", color=color, mec="white", label=label)
left.plot(score, true[winner], "o", ms=14, mfc="none", color="k", label="winner")
left.axline((0.9, 0.9), slope=1, color="0.6", ls="--")
left.set(title=f"one search: {BUDGET} pipelines", xlabel="validation accuracy", ylabel="true accuracy")
left.legend()
names = ["best validation score", "true: random search", "true: halving", "true: ensemble"]
for row, style, name in zip(table, ["k--", "C0", "C2", "C6"], names):
    right.plot(budgets, row, style, label=name)
right.set(title=f"average of {REPEATS} searches", xlabel="budget (full trainings)", ylabel="accuracy")
right.legend()

kind, settings, scale = pipelines[winner]
print(f"winner: {kind.__name__} {tuple(float(f'{s:.2g}') for s in settings)}, {'scaled' if scale else 'not scaled'}")
print(f"its validation accuracy {score:.1%}, its true accuracy {true[winner]:.1%}")
print("budget                   " + "".join(f"{b:>7}" for b in budgets))
for name, row in zip(names, table):
    print(f"{name:<25}" + "".join(f"{v:7.1%}" for v in row))
plt.show()
