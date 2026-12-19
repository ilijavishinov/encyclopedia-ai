"""Occam's razor: why short explanations generalize.

Grows a decision tree on noisy labels, counts the bits needed to write down the
tree and its mistakes, and compares the shortest message with the true error.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
RULE = "box"          # box, band, chessboard, coin flips
LANGUAGE = "upright"  # upright: cut x1 or x2;  diagonal: cut x1 + x2 or x2 - x1
N = 300               # training examples
FLIPPED = 0.1         # share of labels flipped at random
SHOWN = 25            # number of leaves in the left picture
SEED = 1

POSITIONS, MAX_LEAVES, DELTA = 32, 40, 0.05
RULES = {
    "box": lambda x, y: (x > 0.2) & (x < 0.65) & (y > 0.3) & (y < 0.8),
    "band": lambda x, y: abs(y - x) < 0.25,
    "chessboard": lambda x, y: (np.floor(4 * x) + np.floor(4 * y)) % 2 == 0,
    "coin flips": lambda x, y: np.ones(len(x), bool),
}
noise = 0.5 if RULE == "coin flips" else FLIPPED
rng = np.random.default_rng(SEED)


def questions(X):
    """The two coordinates that a question may ask about, as whole numbers 0..31."""
    x, y = X.T
    U = np.c_[x, y] if LANGUAGE == "upright" else np.c_[(x + y) / 2, (y - x + 1) / 2]
    return np.minimum((U * POSITIONS).astype(int), POSITIONS - 1)


def best_cut(U, y):
    """The cut that lowers the Gini impurity most: (gain, coordinate, position)."""
    impurity = lambda ones, n: 2 * ones * (n - ones) / np.maximum(n, 1)
    best = (1e-9, None, None)
    for axis in (0, 1):
        n_left = np.cumsum(np.bincount(U[:, axis], minlength=POSITIONS))[:-1]
        ones_left = np.cumsum(np.bincount(U[:, axis], y, POSITIONS))[:-1]
        n_right, ones_right = len(y) - n_left, y.sum() - ones_left
        gain = impurity(y.sum(), len(y)) - impurity(ones_left, n_left) - impurity(ones_right, n_right)
        gain[(n_left == 0) | (n_right == 0)] = 0
        i = int(np.argmax(gain))
        if gain[i] > best[0]:
            best = (gain[i], axis, i + 1)
    return best


def grow(U, y, U_new):
    """Split the most promising leaf again and again. Yields (mistakes, predictions for U_new)."""
    leaves = [(np.arange(len(y)), np.arange(len(U_new)))]
    cuts = [best_cut(U, y)]
    while True:
        prediction, mistakes = np.zeros(len(U_new), int), 0
        for train, new in leaves:
            label = int(2 * y[train].sum() >= len(train))
            prediction[new], mistakes = label, mistakes + np.sum(y[train] != label)
        yield mistakes, prediction
        i = int(np.argmax([gain for gain, *_ in cuts]))
        gain, axis, position = cuts[i]
        if axis is None or len(leaves) == MAX_LEAVES:
            return
        (train, new), _ = leaves.pop(i), cuts.pop(i)
        for side in (np.less, np.greater_equal):
            part = train[side(U[train, axis], position)]
            leaves.append((part, new[side(U_new[new, axis], position)]))
            cuts.append(best_cut(U[part], y[part]))


def log2_choose(n, k):
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / np.log(2)


# --- compute ------------------------------------------------------------
X = rng.random((N, 2))
y = np.where(rng.random(N) < noise, ~RULES[RULE](*X.T), RULES[RULE](*X.T)).astype(int)
g = (np.arange(96) + 0.5) / 96
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
truth = RULES[RULE](*grid.T)

mistakes, maps = map(np.array, zip(*grow(questions(X), y, questions(grid))))
leaves = np.arange(1, len(mistakes) + 1)
tree_bits = (2 * leaves - 1) + 6 * (leaves - 1) + leaves         # structure + questions + answers
mistake_bits = np.log2(N + 1) + log2_choose(N, mistakes)
message = tree_bits + mistake_bits
true_error = noise + (1 - 2 * noise) * (maps != truth).mean(1)
bound = mistakes / N + np.sqrt((tree_bits * np.log(2) + np.log(1 / DELTA)) / (2 * N))
best, shown = int(np.argmin(message)), min(SHOWN, len(leaves)) - 1

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["shown", "best"], ["bits", "errors"]], figsize=(9, 8.2), layout="constrained",
                             height_ratios=[1.25, 1])
for key, i in [("shown", shown), ("best", best)]:
    ax[key].imshow(maps[i].reshape(96, 96), origin="lower", extent=(0, 1, 0, 1), vmin=0, vmax=1,
                   cmap=ListedColormap(["#fde3d5", "#c3dbf7"]))
    for c, color in [(1, "C0"), (0, "C1")]:
        ax[key].scatter(*X[y == c].T, s=9, color=color)
    name = "shortest message" if key == "best" else "tree shown"
    ax[key].set(title=f"{name}: {leaves[i]} leaves\n{message[i]:.0f} bits, true error {true_error[i]:.1%}",
                xlabel="x₁", ylabel="x₂")
    ax[key].grid(False)
ax["bits"].bar(leaves, tree_bits, color="C6", label="bits for the tree")
ax["bits"].bar(leaves, mistake_bits, bottom=tree_bits, color="C3", label="bits for its mistakes")
ax["bits"].plot(leaves[best], message[best] + 12, "k*", ms=11, label="shortest message")
ax["bits"].set(xlabel="leaves k", ylabel="message length (bits)")
ax["bits"].legend()
ax["errors"].plot(leaves, bound, "C6--", lw=2, label="Occam bound")
ax["errors"].plot(leaves, true_error, "C2", lw=2, label="true error")
ax["errors"].plot(leaves, mistakes / N, color="0.4", lw=2, label="training error")
ax["errors"].axvline(leaves[best], color="k", ls=":", label="shortest message")
ax["errors"].set(xlabel="leaves k", ylabel="error rate", ylim=(0, None))
ax["errors"].legend()

print("                 leaves   bits   training error   true error   Occam bound")
for name, i in [("shown", shown), ("shortest message", best), ("lowest true error", int(np.argmin(true_error)))]:
    print(f"{name:<18}{leaves[i]:>5}{message[i]:>7.0f}{mistakes[i] / N:>17.1%}{true_error[i]:>13.1%}{bound[i]:>14.2f}")
plt.show()
