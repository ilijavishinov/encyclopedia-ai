"""Gradient boosting for regression: each small tree repairs the errors that are still left.

Starts from the mean, fits a shallow tree to the residuals, adds a damped version of it, and repeats.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ROUNDS = 5             # M, the number of trees in the upper plots, 0 to 199
LEARNING_RATE = 0.3    # eta, the share of each tree that is added, 0.01 to 1
DEPTH = 2              # depth of every tree, 1 to 5
NOISE = 0.2            # 0.02 to 0.6
SEED = 25
MAX_ROUNDS = 200       # length of the error curves
MIN_LEAF = 2


def f(x):
    return np.sin(6 * x) * (1 - x) + 0.6 * x**2


def grow(x, r, depth):
    """Regression tree on one feature: either a number (leaf) or (cut, left tree, right tree)."""
    n = len(r)
    if depth == 0 or n < 2 * MIN_LEAF:
        return r.mean()
    order = x.argsort()
    x, r = x[order], r[order]
    n_left = np.arange(1, n)
    sum_left = r.cumsum()[:-1]
    # the squared error that is left after a cut is sum(r²) minus this score, so larger is better
    score = sum_left**2 / n_left + (r.sum() - sum_left) ** 2 / (n - n_left)
    score[(n_left < MIN_LEAF) | (n - n_left < MIN_LEAF)] = -np.inf
    i = score.argmax()
    if score[i] < r.sum() ** 2 / n + 1e-12:
        return r.mean()                                    # no cut helps
    return (x[i] + x[i + 1]) / 2, grow(x[:i + 1], r[:i + 1], depth - 1), grow(x[i + 1:], r[i + 1:], depth - 1)


def predict(tree, x):
    if not isinstance(tree, tuple):
        return np.full(len(x), tree)
    cut, left, right = tree
    return np.where(x <= cut, predict(left, x), predict(right, x))


def boost(x, y):
    """The starting value and the list of trees."""
    start, trees = y.mean(), []
    F = np.full(len(y), start)
    for _ in range(MAX_ROUNDS):
        residual = y - F                                   # minus the gradient of the loss (y - F)² / 2
        trees.append(grow(x, residual, DEPTH))
        F += LEARNING_RATE * predict(trees[-1], x)
    return start, trees


def stages(x):
    """Prediction of the ensemble after 0, 1, ..., MAX_ROUNDS trees (rounds x points)."""
    steps = [np.full(len(x), start)] + [LEARNING_RATE * predict(tree, x) for tree in trees]
    return np.cumsum(steps, axis=0)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x, x_test = rng.uniform(size=70), rng.uniform(size=300)
y, y_test = f(x) + rng.normal(0, NOISE, 70), f(x_test) + rng.normal(0, NOISE, 300)
start, trees = boost(x, y)
train = ((stages(x) - y) ** 2).mean(axis=1)
test = ((stages(x_test) - y_test) ** 2).mean(axis=1)
best = test.argmin()

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 8.6), height_ratios=[1.4, 1, 1],
                                          layout="constrained")
grid = np.linspace(0, 1, 800)
top.plot(grid, f(grid), "k--", lw=1.3, label="true function")
top.plot(x, y, "o", color="C1", ms=4.5, label="training data")
top.plot(grid, stages(grid)[ROUNDS], color="C0", lw=2.4, label=f"sum of {ROUNDS} trees")
top.set(title=f"learning rate {LEARNING_RATE:g}, trees of depth {DEPTH}", ylabel="y")
top.legend()

residual = y - stages(x)[ROUNDS]
middle.vlines(x, 0, residual, color="C1", lw=1, alpha=0.5)
middle.plot(x, residual, "o", color="C1", ms=4, label="what is still wrong")
middle.plot(grid, predict(trees[ROUNDS], grid), color="C6", lw=2.2, label=f"tree {ROUNDS + 1}, fitted to it")
middle.set(title=f"the next round: residuals after {ROUNDS} trees", xlabel="x", ylabel="residual")
middle.legend()

bottom.plot(train, color="C0", label="training error")
bottom.plot(test, color="C0", ls="--", label="test error")
bottom.axhline(NOISE**2, color="0.5", ls=":", label="noise σ², the best possible")
bottom.axvline(ROUNDS, color="0.6", lw=1)
bottom.plot(best, test[best], "o", color="C0", mec="k", label=f"best: {best} trees")
bottom.set(title="error after every round", xlabel="number of trees", ylabel="mean squared error",
           ylim=(0, None))
bottom.legend(ncols=2)

print(f"after {f'{ROUNDS} trees':<12}  training MSE {train[ROUNDS]:.4f}, test MSE {test[ROUNDS]:.4f}")
print(f"after {f'{MAX_ROUNDS} trees':<12}  training MSE {train[-1]:.4f}, test MSE {test[-1]:.4f}")
print(f"best for the test set: {best} trees, MSE {test[best]:.4f}")
print(f"noise floor σ²      {NOISE**2:.4f}")
plt.show()
