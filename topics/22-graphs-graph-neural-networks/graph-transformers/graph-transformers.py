"""Graph transformers: attention needs to be told about the graph.

Every node must report the average of the numbers held exactly D hops away.
Compares attention without any encoding, with a learned bias per hop distance
(Graphormer), with Laplacian positions, and plain message passing.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "sensor"     # sensor, ring, tree, two
D = 4                # the task: read the nodes exactly D hops away
LAYERS = 3           # rounds of message passing
EIGENVECTORS = 6     # number of Laplacian positional encodings, 1 to 12
STEPS = 240
SEED = 12


def hop_distances(A):
    n = len(A)
    dist, reached = np.where(np.eye(n) > 0, 0, 99), np.eye(n) > 0
    for hop in range(1, n):
        new = (reached @ A > 0) & ~reached
        dist[new], reached = hop, reached | new
    return dist


def make_graph(kind, seed, size=24):
    """Positions, adjacency matrix, hop distances and Laplacian eigenvectors of a connected graph."""
    rng = np.random.default_rng(seed)
    while True:
        if kind == "sensor":                    # random points, linked when close
            P = rng.uniform([-1.3, -0.95], [1.3, 0.95], (40, 2))
            A = (np.linalg.norm(P[:, None] - P, axis=-1) < 0.46) & ~np.eye(40, dtype=bool)
        else:
            n = {"ring": size, "tree": 31, "two": 28}[kind]
            A = np.zeros((n, n), bool)
            t = 2 * np.pi * np.arange(n) / n
            P = np.c_[1.35 * np.cos(t), np.sin(t)]
            if kind == "ring":
                edges = [(i, (i + 1) % n) for i in range(n)]
            elif kind == "tree":
                edges = [(i, (i - 1) // 2) for i in range(1, n)]
            else:                               # two random groups joined by one bridge
                edges = [(i, j) for i in range(n) for j in rng.choice(
                    [j for j in range(n) if j != i and (j < 14) == (i < 14)], 2, replace=False)] + [(13, 14)]
                P = P * 0.45 + np.where(np.arange(n) < 14, -0.8, 0.8)[:, None] * [1, 0]
            for i, j in edges:
                A[i, j] = A[j, i] = True
        A = A.astype(float)
        dist = hop_distances(A)
        if dist.max() < 99:
            break
    d = A.sum(1)
    laplacian = np.eye(len(A)) - A / np.sqrt(np.outer(d, d))
    vectors = np.linalg.eigh(laplacian)[1][:, 1:13] * np.sqrt(len(A))       # skip the constant one
    return P, A, dist, vectors * np.sign(vectors[abs(vectors).argmax(0), np.arange(12)])


def wanted(dist):
    """The matrix T in: output = T @ input. Rows without any node at distance D are ignored."""
    at_d = (dist == D).astype(float)
    count = at_d.sum(1)
    return at_d / np.maximum(count, 1)[:, None], count > 0


def error(weights, dist):
    """Expected squared error for random inputs; 1 = no better than always answering 0."""
    T, use = wanted(dist)
    return ((weights - T)[use] ** 2).sum() / (T[use] ** 2).sum()


def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train(scores, gradient, params, dist):
    """Learn the score parameters and one output scale with Adam. gradient() maps d loss/d score to params."""
    T, use = wanted(dist)
    params = [np.array(p, float) for p in params] + [np.ones(1)]
    m, v, curve = [0 * p for p in params], [0 * p for p in params], []
    for step in range(1, STEPS + 1):
        a = softmax(scores(*params[:-1]))
        g = 2 * (params[-1] * a - T) * use[:, None] / use.sum()             # d loss / d weight
        d_score = params[-1] * a * (g - (a * g).sum(1, keepdims=True))      # through the softmax
        for i, grad in enumerate([*gradient(d_score), np.array([(a * g).sum()])]):
            m[i], v[i] = 0.9 * m[i] + 0.1 * grad, 0.999 * v[i] + 0.001 * grad**2
            params[i] -= 0.12 * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-9)
        curve.append(error(params[-1] * softmax(scores(*params[:-1])), dist))
    return params, curve


P, A, dist, vectors = make_graph(GRAPH, SEED)
_, A_new, dist_new, vectors_new = make_graph(GRAPH, SEED + 29, size=30)     # a graph nobody trained on
far, pe, pe_new = 16, vectors[:, :EIGENVECTORS], vectors_new[:, :EIGENVECTORS]

# 1. attention without encoding: all nodes look alike, so all get the same weight
results = {"no encoding": [np.full((len(M), len(M)), 1 / len(M)) for M in (A, A_new)]}

# 2. Graphormer: one learned number per hop distance
(bias, scale), curve_bias = train(lambda b: b[np.minimum(dist, far - 1)],
                                  lambda ds: [np.bincount(np.minimum(dist, far - 1).ravel(), ds.ravel(), far)],
                                  [np.zeros(far)], dist)
results["distance bias"] = [scale * softmax(bias[np.minimum(x, far - 1)]) for x in (dist, dist_new)]

# 3. Laplacian positions: score = p_i' M p_j
start = np.random.default_rng(3).normal(0, 0.05, (EIGENVECTORS, EIGENVECTORS))
(M, scale), curve_pe = train(lambda M: pe @ M @ pe.T, lambda ds: [pe.T @ ds @ pe], [start], dist)
results["Laplacian positions"] = [scale * softmax(p @ M @ p.T) for p in (pe, pe_new)]
flips = np.random.default_rng(0).choice([-1, 1], (20, EIGENVECTORS))
flipped = np.mean([error(scale * softmax((pe * f) @ M @ (pe * f).T), dist) for f in flips])


# 4. message passing: the best mix of 0, 1, ..., LAYERS steps along the edges (exact least squares)
def steps_along_edges(A):
    walk = A / A.sum(1, keepdims=True)
    return np.stack([np.linalg.matrix_power(walk, k) for k in range(LAYERS + 1)])


T, use = wanted(dist)
mix = np.linalg.lstsq(steps_along_edges(A)[:, use].reshape(LAYERS + 1, -1).T, T[use].ravel(), rcond=None)[0]
results["message passing"] = [np.tensordot(mix, steps_along_edges(B), 1) for B in (A, A_new)]

# --- draw ---------------------------------------------------------------
colors = {"no encoding": "0.5", "distance bias": "C0", "Laplacian positions": "C2", "message passing": "C1"}
fig, ax = plt.subplot_mosaic([["a", "b"], ["bars", "curve"]], figsize=(10, 7.5), height_ratios=[1.3, 1], layout="constrained")
node = np.where(use, dist.sum(1), -1).argmax()
for key, name in [("a", "distance bias"), ("b", "Laplacian positions")]:
    for i, j in np.argwhere(np.triu(A)):
        ax[key].plot(*P[[i, j]].T, color="0.8", lw=1, zorder=1)
    w = results[name][0][node]
    ax[key].scatter(*P.T, c=w, cmap="RdBu_r", vmin=-abs(w).max(), vmax=abs(w).max(), s=90, zorder=2,
                    edgecolor=np.where(dist[node] == D, "#f2a600", "#888888"), lw=np.where(dist[node] == D, 3, 0.8))
    ax[key].scatter(*P[node], s=260, facecolor="none", edgecolor="k", lw=2.5, zorder=3)
    ax[key].set(title=f"{name}: what the circled node reads\n(yellow = should be read)", aspect="equal")
    ax[key].axis("off")
hops = np.arange(min(dist.max(), 12) + 1)
for k, (name, W) in enumerate([("wanted", T), *((n, r[0]) for n, r in results.items())]):
    total = [W[use][dist[use] == h].sum() / use.sum() for h in hops]
    ax["bars"].bar(hops + 0.17 * (k - 2), total, 0.16, color=colors.get(name, "C3"), label=name)
ax["bars"].set(xlabel="hops from the receiving node", ylabel="total weight")
ax["bars"].legend(fontsize=7.5)
ax["curve"].plot(curve_bias, color="C0", label="distance bias")
ax["curve"].plot(curve_pe, color="C2", label=f"{EIGENVECTORS} Laplacian vectors")
for name in ("no encoding", "message passing"):
    ax["curve"].axhline(error(results[name][0], dist), color=colors[name], ls="--", label=name)
ax["curve"].set(xlabel="training step", ylabel="error", ylim=(0, 1.08))
ax["curve"].legend(fontsize=7.5)

print(f"{GRAPH}: {len(A)} nodes, task: read nodes {D} hops away, {LAYERS} message passing layers")
print(f"{'error (1 = useless)':<24}{'this graph':>12}{'new graph':>12}")
for name, (here, new) in results.items():
    print(f"{name:<24}{error(here, dist):>12.3f}{error(new, dist_new):>12.3f}")
print(f"Laplacian positions after random sign flips: {flipped:.2f}")
plt.show()
