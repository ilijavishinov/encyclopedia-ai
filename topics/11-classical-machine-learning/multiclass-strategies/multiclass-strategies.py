"""Multiclass strategies.

Builds a K-class classifier from yes/no classifiers in three ways (one-vs-rest,
one-vs-one, error-correcting output code) and compares them with a joint softmax model.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LAYOUT = "row"       # ring, row
K = 5                # number of classes
SPREAD = 0.10        # standard deviation of each class
FEATURES = "linear"  # linear, quadratic
PER_CLASS = 40
RIDGE = 0.1
SEED = 7

rng = np.random.default_rng(SEED)
if LAYOUT == "ring":
    angle = 2 * np.pi * np.arange(K) / K + 0.5
    centres = 0.68 * np.c_[np.cos(angle), np.sin(angle)]
else:
    centres = np.c_[np.linspace(-0.85, 0.85, K), np.linspace(-0.25, 0.25, K)]


def sample(per_class):
    y = np.arange(per_class * K) % K
    return centres[y] + rng.normal(0, SPREAD, (len(y), 2)), y


def phi(X):
    x1, x2 = X.T
    columns = [np.ones(len(X)), x1, x2]
    if FEATURES == "quadratic":
        columns += [x1**2, x1 * x2, x2**2]
    return np.column_stack(columns)


def softmax(S):
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)


def fit_softmax(Z, labels, classes):
    """Newton's method with step halving. Class 0 has score 0; with 2 classes this is logistic regression."""
    n, d, m = *Z.shape, classes - 1
    target = np.eye(classes)[labels][:, 1:]

    def scores(W):
        return np.c_[np.zeros(n), Z @ W.T]

    def objective(W):
        S = scores(W)
        return np.sum(np.logaddexp.reduce(S, axis=1) - S[np.arange(n), labels]) + RIDGE / 2 * np.sum(W**2)

    W = np.zeros((m, d))
    for _ in range(25):
        P = softmax(scores(W))[:, 1:]
        grad = (P - target).T @ Z + RIDGE * W
        curve = np.einsum("ia,ab->iab", P, np.eye(m)) - np.einsum("ia,ib->iab", P, P)
        H = np.einsum("iab,ij,ik->ajbk", curve, Z, Z).reshape(m * d, m * d) + RIDGE * np.eye(m * d)
        step, size = np.linalg.solve(H, grad.ravel()).reshape(m, d), 1.0
        while objective(W - size * step) > objective(W) and size > 1e-4:
            size /= 2
        W = W - size * step
        if abs(size * step).max() < 1e-5:
            break
    return W


def fit_yes_no(Z, yes):
    return fit_softmax(Z, yes.astype(int), 2)[0]


X, y = sample(PER_CLASS)
Z = phi(X)
rest = np.array([fit_yes_no(Z, y == k) for k in range(K)])
pairs = [(a, b, fit_yes_no(Z[(y == a) | (y == b)], y[(y == a) | (y == b)] == a)) for a, b in combinations(range(K), 2)]
# exhaustive code: one column for every way to split the classes into two groups
code = np.array([[1] + [c >> (K - 1 - k) & 1 for k in range(1, K)] for c in range(2 ** (K - 1) - 1)]).T
bits = np.array([fit_yes_no(Z, code[y, column] == 1) for column in range(code.shape[1])])
joint = np.vstack([np.zeros(Z.shape[1]), fit_softmax(Z, y, K)])


def decide(X):
    """For each strategy: predicted class, and where the bare yes/no answers do not settle it."""
    Z, n = phi(X), len(X)
    detector = Z @ rest.T
    wins, strength = np.zeros((n, K)), np.zeros((n, K))
    for a, b, w in pairs:
        s = Z @ w
        wins[np.arange(n), np.where(s > 0, a, b)] += 1
        p = 1 / (1 + np.exp(-s))
        strength[:, a] += p
        strength[:, b] += 1 - p
    s = Z @ bits.T
    wrong = ((s > 0)[:, None, :] != (code == 1)[None]).sum(axis=2)
    unsure = abs(code[None] - (1 / (1 + np.exp(-s)))[:, None, :]).sum(axis=2)
    return {
        "one-vs-rest": (detector.argmax(1), (detector > 0).sum(1) != 1),
        "one-vs-one": ((wins + 1e-3 * strength).argmax(1), (wins == wins.max(1, keepdims=True)).sum(1) > 1),
        "output code": ((wrong + 1e-3 * unsure).argmin(1), (wrong == wrong.min(1, keepdims=True)).sum(1) > 1),
        "softmax": ((Z @ joint.T).argmax(1), np.zeros(n, bool)),
    }


X_test, y_test = sample(2000)
test = decide(X_test)
models = {"one-vs-rest": K, "one-vs-one": len(pairs), "output code": code.shape[1], "softmax": 1}

# --- draw ---------------------------------------------------------------
gx, gy = np.meshgrid(np.linspace(-1.2, 1.2, 240), np.linspace(-0.9, 0.9, 180))
regions = decide(np.c_[gx.ravel(), gy.ravel()])
palette = plt.matplotlib.colors.ListedColormap(["C0", "C1", "C2", "C6", "C4", "C3"][:K])
fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
for ax, (name, (winner, undecided)) in zip(axes.flat, regions.items()):
    extent = (-1.2, 1.2, -0.9, 0.9)
    ax.imshow(winner.reshape(gx.shape), origin="lower", extent=extent, cmap=palette, vmin=-0.5, vmax=K - 0.5, alpha=0.35)
    grey = np.ma.masked_equal(undecided.reshape(gx.shape), 0)
    ax.imshow(grey, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=2, alpha=0.6)
    ax.scatter(*X.T, c=y, cmap=palette, vmin=-0.5, vmax=K - 0.5, s=12, edgecolor="white", lw=0.4)
    ax.set_title(f"{name}: {np.mean(test[name][0] == y_test):.1%} correct (grey: undecided)")
    ax.grid(False)

print(f"{'strategy':<14}{'models':>7}{'test accuracy':>15}{'undecided points':>18}")
for name, (winner, undecided) in test.items():
    print(f"{name:<14}{models[name]:>7}{np.mean(winner == y_test):>15.1%}{undecided.mean():>18.1%}")
plt.show()
