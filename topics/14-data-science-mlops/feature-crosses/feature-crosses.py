"""Feature crosses & polynomial features.

A logistic regression on powers or bins of two columns, with and without their products.
Without the product column a linear model cannot learn a checkerboard.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "xor"          # xor, ring, moons
BLOCKS = "powers"     # powers, bins
CROSS = True          # multiply the blocks of the two columns
SIZE = 2              # highest power, or number of bins per column
PENALTY = 0.1
N = 200               # training points
N_TEST = 2000
MAX_SIZE = 8
SEED = 1

rng = np.random.default_rng(SEED)


def make_data(n):
    """Both columns lie in [-1, 1]; 3% of the labels are flipped."""
    if DATA == "moons":
        y = np.arange(n) % 2
        t = np.pi * rng.random(n)
        X = np.c_[np.where(y, 1 - np.cos(t), np.cos(t)) - 0.5, np.where(y, 0.5 - np.sin(t), np.sin(t)) - 0.25]
        X = np.clip(X * [1 / 1.8, 0.9] + rng.normal(0, 0.1, (n, 2)), -1, 1)
    else:
        X = rng.uniform(-1, 1, (n, 2))
        y = (X[:, 0] * X[:, 1] > 0) if DATA == "xor" else ((X**2).sum(1) < 0.5)
    return X, np.where(rng.random(n) < 0.03, 1 - y, y).astype(int)


def columns(size, cross):
    """(i, j) stands for block i of column 1 times block j of column 2; 0 means 'leave it out'."""
    pairs = [(i, j) for i in range(size + 1) for j in range(size + 1)]
    alone = [(i, j) for i, j in pairs if (i == 0) != (j == 0)]
    if not cross:
        return alone
    if BLOCKS == "bins":
        return [(i, j) for i, j in pairs if i and j]
    return [(i, j) for i, j in pairs if 0 < i + j <= size]


def build(X, size, cross):
    if BLOCKS == "powers":
        blocks = [np.array([x**i for i in range(size + 1)]) for x in X.T]
    else:
        which = [np.minimum(size - 1, ((x + 1) / 2 * size).astype(int)) + 1 for x in X.T]
        blocks = [np.array([np.ones(len(X))] + [w == i for i in range(1, size + 1)], float) for w in which]
    return np.c_[np.ones(len(X)), np.array([blocks[0][i] * blocks[1][j] for i, j in columns(size, cross)]).T]


def fit(Z, y):
    """Logistic regression with an L2 penalty (Newton's method with a step limit)."""
    w, ridge = np.zeros(Z.shape[1]), np.diag([1e-4] + [PENALTY] * (Z.shape[1] - 1))
    for _ in range(8):
        p = 1 / (1 + np.exp(-Z @ w))
        H = (Z * np.maximum(p * (1 - p), 1e-5)[:, None]).T @ Z + ridge
        step = np.linalg.solve(H, Z.T @ (y - p) - ridge @ w)
        w = w + step * min(1, 8 / abs(step).max())
    return w


# --- compute ------------------------------------------------------------
X, y = make_data(N)
X_test, y_test = make_data(N_TEST)
sizes = np.arange(1, MAX_SIZE + 1)
accuracy = {}
for cross in (False, True):
    for s in sizes:
        w = fit(build(X, s, cross), y)
        accuracy[cross, s] = [np.mean((build(A, s, cross) @ w > 0) == b) for A, b in [(X, y), (X_test, y_test)]]
w = fit(build(X, SIZE, CROSS), y)
weights = np.full((SIZE + 1, SIZE + 1), np.nan)
for (i, j), value in zip(columns(SIZE, CROSS), w[1:]):
    weights[j, i] = value

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
g = np.linspace(-1, 1, 201)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
p = 1 / (1 + np.exp(-(build(grid, SIZE, CROSS) @ w))).reshape(201, 201)
a.imshow(p, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r", vmin=-0.3, vmax=1.3, alpha=0.6, aspect="auto")
for k in (0, 1):
    a.scatter(*X[y == k].T, s=14, color=f"C{k}", edgecolor="white", lw=0.4)
if np.ptp(p) > 0.02:
    a.contour(g, g, p, levels=[0.5], colors="k")
a.grid(False)
a.set(title=f"{BLOCKS} up to size {SIZE}, {'crossed' if CROSS else 'not crossed'}", xlabel="$x_1$", ylabel="$x_2$")

for cross, color in [(True, "C2"), (False, "C3")]:
    train, new = np.array([accuracy[cross, s] for s in sizes]).T
    b.plot(sizes, new, color=color, lw=2.5, label=f"{'crossed' if cross else 'not crossed'}, new data")
    b.plot(sizes, train, "--", color=color, lw=1.2, label="  on the training points")
b.axvline(SIZE, color="k", ls=":", lw=1)
b.set(title="accuracy", xlabel="highest power" if BLOCKS == "powers" else "bins per column", ylim=(0.4, 1.01))
b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
b.legend(loc="center right")

limit = max(1, np.nanmax(abs(weights)))
image = c.imshow(weights, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
names = ["–"] + [f"{'power' if BLOCKS == 'powers' else 'bin'} {i}" for i in range(1, SIZE + 1)]
c.set(title="learned weight of every column", xticks=range(SIZE + 1), yticks=range(SIZE + 1), xticklabels=names,
      yticklabels=names, xlabel="block of $x_1$", ylabel="block of $x_2$")
c.grid(False)
fig.colorbar(image, ax=c, shrink=0.8)

print(f"{DATA}, {BLOCKS} of size {SIZE}")
for cross in (False, True):
    train, new = accuracy[cross, SIZE]
    name = "crossed" if cross else "not crossed"
    print(f"{name:<12} {len(columns(SIZE, cross)):>3} columns   training {train:.1%}   new data {new:.1%}")
plt.show()
