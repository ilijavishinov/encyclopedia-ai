"""Spectral graph convolution and its Chebyshev polynomial version.

Splits a signal on a graph into frequencies, learns a polynomial filter by
gradient descent, and applies that filter with neighbour-to-neighbour steps only.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "sensor"     # sensor, ring, grid, groups
FILTER = "low"       # low, heat, high, band, gcn (gcn = K layers of plain averaging)
K = 8                # order of the polynomial = how many hops the filter reaches
SELF_LOOPS = False   # the GCN trick; try FILTER = "gcn" on the ring with and without
SPIKE = 0            # node that gets the test spike
SEED = 4

TARGETS = {
    "low": lambda lam: 1 / (1 + np.exp((lam - 0.5) * 25)),
    "heat": lambda lam: np.exp(-4 * lam),
    "high": lambda lam: 1 - 1 / (1 + np.exp((lam - 0.5) * 25)),
    "band": lambda lam: np.exp(-(((lam - 1) / 0.25) ** 2)),
}
target = TARGETS.get(FILTER)


def make_graph(kind, rng):
    """Node positions and adjacency matrix of a connected graph."""
    if kind == "ring":
        angle = 2 * np.pi * np.arange(48) / 48
        return 0.5 + 0.46 * np.c_[np.cos(angle), np.sin(angle)], (np.roll(np.eye(48), 1, 1) + np.roll(np.eye(48), -1, 1))
    if kind == "grid":
        P = np.stack(np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 8)), -1).reshape(-1, 2)
        return P, (abs(np.linalg.norm(P[:, None] - P, axis=-1) - 1 / 7) < 1e-6).astype(float)
    while True:
        P, reach = rng.uniform(size=(60, 2)), 0.2
        if kind == "groups":
            a = np.pi / 2 * (np.arange(60) % 4) + np.pi / 4
            P, reach = 0.5 + 0.36 * np.c_[np.cos(a), np.sin(a)] + rng.normal(0, 0.075, (60, 2)), 0.15
        A = (np.linalg.norm(P[:, None] - P, axis=-1) < reach) * (1 - np.eye(60))
        if kind == "groups":                       # two random links to the next group
            for g in (0, 0, 1, 1, 2, 2, 3, 3):
                i, j = g + 4 * rng.integers(15), (g + 1) % 4 + 4 * rng.integers(15)
                A[i, j] = A[j, i] = 1
        if np.isfinite(hops(A, 0)).all():
            return P, A


def hops(A, source):
    """Distance from one node to all others (breadth-first search)."""
    d = np.full(len(A), np.inf)
    d[source], front, step = 0, np.array([source]), 0
    while len(front):
        step += 1
        front = np.flatnonzero((A[front].sum(0) > 0) & np.isinf(d))
        d[front] = step
    return d


def spectrum(A, self_loops):
    """Normalised Laplacian, its frequencies (eigenvalues) and patterns (eigenvectors)."""
    A = A + self_loops * np.eye(len(A))
    d = A.sum(1)
    laplacian = np.eye(len(A)) - A / np.sqrt(np.outer(d, d))
    return laplacian, *np.linalg.eigh(laplacian)


def chebyshev(lam):
    """Columns T_0 .. T_K of the Chebyshev polynomials at lam - 1, which lies in [-1, 1]."""
    return np.cos(np.arange(K + 1) * np.arccos(np.clip(lam - 1, -1, 1))[:, None])


def response(lam):
    return (1 - lam) ** K if FILTER == "gcn" else chebyshev(lam) @ theta


def filter_signal(x):
    """Apply the filter WITHOUT eigenvectors: K multiplications with a sparse matrix."""
    step = laplacian - np.eye(len(x))              # L shifted to eigenvalues in [-1, 1]
    if FILTER == "gcn":
        return np.linalg.matrix_power(-step, K) @ x
    previous, current, y = x, step @ x, theta[0] * x
    for k in range(1, K + 1):
        y = y + theta[k] * current
        previous, current = current, 2 * step @ current - previous
    return y


# --- learn theta by gradient descent ------------------------------------
rng = np.random.default_rng(SEED)
position, A = make_graph(GRAPH, rng)
laplacian, lam, U = spectrum(A, SELF_LOOPS)
theta = np.zeros(K + 1)
if target:
    T = chebyshev(lam)                             # for random input signals the expected loss is
    gram = T.T @ T / len(lam)                      # the squared error averaged over the frequencies
    for _ in range(1200):
        theta -= (gram @ theta - T.T @ target(lam) / len(lam)) / np.linalg.eigvalsh(gram).max()

# --- a slow trend plus noise, and a spike -------------------------------
slow = spectrum(A, False)[2][:, :5]                # the five slowest patterns of the graph
clean = np.sqrt(len(A)) * 0.75 * slow @ [0, 1, 0.8, 0.6, 0.5]
noisy = clean + rng.normal(0, 0.7, len(A))
smooth = filter_signal(noisy)
spike = np.eye(len(A))[SPIKE]
spread, distance = abs(filter_signal(spike)), hops(A, SPIKE)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["in", "out"], ["freq", "freq"], ["hops", "hops"]], figsize=(9, 9.5),
                             height_ratios=[1.7, 1, 0.8], layout="constrained")
edges = np.argwhere(np.triu(A, 1))
for key, x, title in [("in", noisy, "input: slow trend + noise"), ("out", smooth, "after the filter")]:
    for i, j in edges:
        ax[key].plot(*position[[i, j]].T, color="0.75", lw=0.8, zorder=1)
    ax[key].scatter(*position.T, c=x, cmap="RdBu_r", vmin=-2.2, vmax=2.2, s=70, edgecolor="0.5", lw=0.6, zorder=2)
    ax[key].set(title=title, aspect="equal")
    ax[key].axis("off")
line = np.linspace(0, 2, 300)
scale = abs(U.T @ noisy).max()
ax["freq"].vlines(lam - 0.004, 0, abs(U.T @ noisy) / scale, color="0.7", lw=2, label="signal: strength per frequency")
ax["freq"].vlines(lam + 0.004, 0, abs(U.T @ smooth) / scale, color="C2", lw=2, label="after the filter")
if target:
    ax["freq"].plot(line, target(line), "k--", label="wanted response")
ax["freq"].plot(line, response(line), lw=2.5, label=f"order {K} polynomial" if target else f"(1 - λ)^{K}")
ax["freq"].set(xlabel="frequency λ", ylabel="response g(λ)", ylim=(-0.4, 1.25))
ax["freq"].legend(loc="upper right", fontsize=8)
rings = np.arange(int(distance.max()) + 1)
largest = np.array([spread[distance == r].max() for r in rings])
if target:
    exact = abs(U @ (target(lam) * (U.T @ spike)))
    ax["hops"].bar(rings - 0.2, [max(exact[distance == r].max(), 1e-4) for r in rings], 0.38, color="0.7", label="exact filter")
ax["hops"].bar(rings + 0.2, np.maximum(largest, 1e-4), 0.38, color="C0", label="polynomial" if target else "GCN layers")
ax["hops"].set(xlabel="hops from the spike", ylabel="largest |output|", yscale="log", ylim=(1e-4, 2))
ax["hops"].legend()


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


print(f"graph                  {GRAPH}: {len(A)} nodes, {len(edges)} edges, largest frequency {lam.max():.2f}")
print(f"signal error           {rmse(noisy, clean):.2f} before, {rmse(smooth, clean):.2f} after the filter")
print(f"farthest node reached  {rings[largest > 1e-9].max()} hops (K = {K})")
if target:
    other = spectrum(make_graph("sensor", np.random.default_rng(77))[1], SELF_LOOPS)[1]
    print(f"filter error           {rmse(response(lam), target(lam)):.3f} here, "
          f"{rmse(response(other), target(other)):.3f} on a new graph")
else:
    print(f"response at largest λ  {response(lam.max()):.3f}")
plt.show()
