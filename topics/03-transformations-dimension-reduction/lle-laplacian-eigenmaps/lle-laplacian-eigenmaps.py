"""Locally linear embedding and Laplacian eigenmaps.

Unrolls a curved sheet (or a knot) using only each point's nearest
neighbours: both methods end in the bottom eigenvectors of a sparse matrix.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "S-curve"   # S-curve, Swiss roll, knot
N = 400             # number of points
K = 8               # number of neighbours
WIDTH = 7.0         # width of the sheet (its length is about 10)
LLE_REG = 1e-3      # regularisation of the LLE weights
SEED = 2

rng = np.random.default_rng(SEED)


def make_data():
    """3-D points plus their hidden position along (u) and across (h) the shape."""
    u, h = rng.uniform(size=N), rng.uniform(size=N)
    if SHAPE == "S-curve":
        t = 3 * np.pi * (u - 0.5)
        X = np.c_[np.sin(t), WIDTH * (h - 0.5), np.sign(t) * (np.cos(t) - 1)]
    elif SHAPE == "Swiss roll":
        t = np.sqrt(22 + 99 * u)
        X = np.c_[t * np.cos(t) / 5, WIDTH * (h - 0.5), t * np.sin(t) / 5]
    else:  # trefoil knot: a closed curve, so only the position along it exists
        u = (np.arange(N) + 0.6 * u) / N
        t, h = 2 * np.pi * u, np.zeros(N)
        X = np.c_[np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)] / 2
    return X, u, h


def lle(X, neighbours):
    """Recipes first (weights that rebuild each point), then flat points that satisfy the same recipes."""
    W = np.zeros((N, N))
    for i, nb in enumerate(neighbours):
        Z = X[nb] - X[i]
        G = Z @ Z.T
        G += np.eye(K) * LLE_REG * np.trace(G)      # more neighbours than dimensions: G alone is singular
        w = np.linalg.solve(G, np.ones(K))
        W[i, nb] = w / w.sum()
    R = np.eye(N) - W
    return np.linalg.eigh(R.T @ R)[1][:, 1:3], W    # column 0 is the constant vector


def laplacian_eigenmap(A):
    """Solves L y = lambda D y through the symmetric matrix D^-1/2 L D^-1/2."""
    d = A.sum(1)
    L_sym = np.eye(N) - A / np.sqrt(np.outer(d, d))
    return np.linalg.eigh(L_sym)[1][:, 1:3] / np.sqrt(d)[:, None]


def recovery(Y, truth):
    """Multiple correlation: how well do the two new coordinates together predict the true position?"""
    design = np.c_[np.ones(N), Y]
    fitted = design @ np.linalg.lstsq(design, truth, rcond=None)[0]
    return np.corrcoef(fitted, truth)[0, 1]


def loop_order(Y, u):
    """For the knot: does the angle around the centre follow the position on the curve? 1 = perfectly."""
    angle = np.arctan2(*(Y - Y.mean(0)).T[::-1])
    return max(abs(np.exp(1j * (angle - s * 2 * np.pi * u)).mean()) for s in (1, -1))


# --- compute ------------------------------------------------------------
X, u, h = make_data()
dist = np.linalg.norm(X[:, None] - X[None], axis=-1)
neighbours = np.argsort(dist, axis=1)[:, 1:K + 1]
A = np.zeros((N, N))
A[np.arange(N)[:, None], neighbours] = 1
A = np.maximum(A, A.T)                              # link if either point lists the other
gap = abs(u[:, None] - u)
gap = np.minimum(gap, 1 - gap) if SHAPE == "knot" else gap
false_links = np.argwhere(np.triu(A * (gap > 0.25)))
reach = np.linalg.matrix_power(np.eye(N) + A / A.sum(1).max(), 2 * N) > 0
pieces = len(np.unique(reach, axis=0))

maps = {"LLE": lle(X, neighbours)[0], "Laplacian eigenmaps": laplacian_eigenmap(A)}

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
cmap = "hsv" if SHAPE == "knot" else "viridis"
ax = fig.add_subplot(2, 1, 1, projection="3d")
links = np.argwhere(np.triu(A))
ax.plot(*np.moveaxis(np.insert(X[links], 2, np.nan, axis=1), -1, 0).reshape(3, -1), color="0.7", lw=0.4)
if len(false_links):
    ax.plot(*np.moveaxis(np.insert(X[false_links], 2, np.nan, axis=1), -1, 0).reshape(3, -1), color="C7", lw=1.5)
ax.scatter(*X.T, c=u, s=14, cmap=cmap, depthshade=False)
ax.set_aspect("equal")
ax.view_init(18, -70)
ax.set(xticks=[], yticks=[], zticks=[])
ax.set_title(f"{SHAPE} with its neighbour graph (red: false links between layers)")
for pos, (name, Y) in zip((3, 4), maps.items()):
    a = fig.add_subplot(2, 2, pos)
    a.scatter(*Y.T, c=u, s=14, cmap=cmap)
    a.set(title=name, xticks=[], yticks=[])

print(f"false links between layers   {len(false_links)}")
print(f"separate pieces of the graph {pieces}")
for name, Y in maps.items():
    if SHAPE == "knot":
        print(f"{name:<20} order around the loop kept: {loop_order(Y, u):.2f}")
    else:
        print(f"{name:<20} recovers position along {recovery(Y, u):.2f}, across {recovery(Y, h):.2f}")
plt.show()
