"""Multi-label & hierarchical classification.

Predicts a set of labels (animal, dog, cat, vehicle, car, bus) per photo with four
methods and scores them label by label and as whole sets.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SIBLINGS_EXCLUDE = 1.0  # 0: dog and cat are independent, 1: an animal is always exactly one of them
CLARITY = 4.0           # how clearly the two features tell the labels apart
N = 400                 # training photos
SEED = 1

LABELS = ["animal", "dog", "cat", "vehicle", "car", "bus"]
PARENT = [None, 0, 0, None, 3, 3]
rng = np.random.default_rng(SEED)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def sample(n):
    X = rng.uniform(-1, 1, (n, 2))
    Y = np.zeros((n, 6), int)
    for parent, side, p in [(0, -1.2, sigmoid(1.4 * CLARITY * X[:, 1])),
                            (3, 1.2, sigmoid(1.4 * CLARITY * (0.8 * X[:, 1] + 0.3 * X[:, 0])))]:
        present = rng.uniform(size=n) < sigmoid(CLARITY * (0.35 + side * X[:, 0]))
        first = rng.uniform(size=n) < p
        p_second = np.where(first, (1 - p) * (1 - SIBLINGS_EXCLUDE), 1 - p + SIBLINGS_EXCLUDE * p)
        second = rng.uniform(size=n) < p_second
        Y[:, parent], Y[:, parent + 1], Y[:, parent + 2] = present, present & first, present & second
    return X, Y


def design(X, *more):
    return np.column_stack([np.ones(len(X)), X, *more])


def logistic(Z, t):
    """Logistic regression with Newton's method and a small ridge penalty."""
    b = np.zeros(Z.shape[1])
    for _ in range(15):
        p = sigmoid(Z @ b)
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + 0.05 * np.eye(len(b))
        b -= np.clip(np.linalg.solve(H, Z.T @ (p - t) + 0.05 * b), -8, 8)
    return b


def softmax_regression(Z, t, classes, steps=3000):
    W, target = np.zeros((Z.shape[1], classes)), np.eye(classes)[t]
    for _ in range(steps):                       # gradient descent with momentum-free steps
        S = Z @ W
        P = np.exp(S - S.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        W -= 1.5 * (Z.T @ (P - target) / len(Z) + 1e-4 * W)
    return W


X, Y = sample(N)
X_test, Y_test = sample(20_000)
Z = design(X)

independent = [logistic(Z, Y[:, j]) for j in range(6)]
chain = [logistic(design(X, Y[:, :j]), Y[:, j]) for j in range(6)]          # sees the true earlier labels
top_down = [logistic(Z, Y[:, j]) if PARENT[j] is None else                  # a child learns from its parent's photos
            logistic(Z[Y[:, PARENT[j]] == 1], Y[Y[:, PARENT[j]] == 1, j]) for j in range(6)]
seen_sets, which = np.unique(Y, axis=0, return_inverse=True)
powerset = softmax_regression(Z, which.ravel(), len(seen_sets))


def predict(X, method):
    Z = design(X)
    if method == "independent":
        return np.array([Z @ b > 0 for b in independent]).T.astype(int)
    if method == "label powerset":
        return seen_sets[(Z @ powerset).argmax(1)]
    Y_hat, P = np.zeros((len(X), 6), int), np.zeros((len(X), 6))
    for j in range(6):
        if method == "classifier chain":         # reads its own earlier answers
            P[:, j] = sigmoid(design(X, Y_hat[:, :j]) @ chain[j])
        else:                                    # top-down: multiply along the path from the root
            P[:, j] = sigmoid(Z @ top_down[j]) * (1 if PARENT[j] is None else P[:, PARENT[j]])
        Y_hat[:, j] = P[:, j] > 0.5
    return Y_hat


def contradicts(Y_hat):
    return np.any([(Y_hat[:, j] == 1) & (Y_hat[:, PARENT[j]] == 0) for j in (1, 2, 4, 5)], axis=0)


methods = ["independent", "classifier chain", "top-down hierarchy", "label powerset"]
scores = {}
for name in methods:
    Y_hat = predict(X_test, name)
    scores[name] = [np.mean(Y_hat == Y_test), np.mean((Y_hat == Y_test).all(axis=1)), contradicts(Y_hat).mean()]

# --- draw ---------------------------------------------------------------
leaf_colors = {1: (0.15, 0.49, 0.88), 2: (0.0, 0.72, 0.58), 4: (0.96, 0.45, 0.19), 5: (0.42, 0.30, 0.89)}
g = np.linspace(-1, 1, 160)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)


def set_color(Y):
    """Mix the colours of the leaf labels in each set; white if there is none."""
    total = np.maximum(Y[:, [1, 2, 4, 5]].sum(1, keepdims=True), 1)
    mixed = sum(Y[:, [j]] * np.array(c) for j, c in leaf_colors.items()) / total
    return np.where(Y[:, [1, 2, 4, 5]].any(1, keepdims=True), mixed, 1.0)


fig, ax = plt.subplot_mosaic([["independent", "classifier chain"], ["bars", "bars"]], figsize=(9, 7.6),
                             height_ratios=[1.5, 1], layout="constrained")
for name in ("independent", "classifier chain"):
    Y_grid = predict(grid, name)
    image = 1 - 0.35 * (1 - set_color(Y_grid))
    image[contradicts(Y_grid)] = (0.93, 0.28, 0.28)
    ax[name].imshow(image.reshape(160, 160, 3), origin="lower", extent=(-1, 1, -1, 1))
    ax[name].scatter(*X[:220].T, s=16, c=set_color(Y[:220]), edgecolor="0.3", lw=0.4)
    ax[name].set(title=f"{name}: predicted set", xlabel="animal ← feature 1 → vehicle", ylabel="feature 2")
    ax[name].grid(False)
for j, c in leaf_colors.items():
    ax["independent"].scatter([], [], color=c, s=20, label=LABELS[j])
ax["independent"].scatter([], [], color=(0.93, 0.28, 0.28), marker="s", label="child without parent")
ax["independent"].legend(loc="lower left", frameon=True, fontsize=7.5, ncols=2)
for k, (name, color) in enumerate(zip(methods, ["C3", "C0", "C2", "C6"])):
    bars = ax["bars"].bar(np.arange(3) + 0.2 * (k - 1.5), scores[name], 0.19, color=color, label=name)
    ax["bars"].bar_label(bars, fmt=lambda v: f"{v:.0%}", fontsize=8)
ax["bars"].set_xticks(range(3), ["single labels right", "whole set right", "contradicts the tree"])
ax["bars"].set_ylim(0, 1.05)
ax["bars"].legend(ncols=2, loc="upper right")

print(f"{'method':<20}{'Hamming loss':>13}{'subset accuracy':>17}{'contradictions':>16}")
for name, (single, whole, bad) in scores.items():
    print(f"{name:<20}{1 - single:>13.1%}{whole:>17.1%}{bad:>16.1%}")
print(f"label sets in the training data: {len(seen_sets)} of 64")
plt.show()
