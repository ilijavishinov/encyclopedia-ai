"""Over-smoothing and over-squashing in deep graph networks.

Follows the averaging part of a GCN exactly, layer by layer: how much of the
differences between nodes survives, and how much a far-away node is still heard.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "two"        # two (groups joined by one bridge), tree, ring, well (connected)
LAYERS = 6
ADDED_EDGES = 4      # compare the original graph with this much rewiring
RESIDUAL = 0.0       # link back to the input at every layer, 0 to 0.5
SEED = 21
MAX_LAYERS = 60


def make_graph(rng):
    """Adjacency matrix and positions for drawing."""
    if GRAPH == "tree":
        n, edges = 31, [(i + 1, i // 2) for i in range(30)]
        level = np.log2(np.arange(1, 32)).astype(int)
        angle = 2 * np.pi * (np.arange(1, 32) - 2**level + 0.5) / 2**level
        P = level[:, None] * np.c_[np.sin(angle), np.cos(angle)] / 4
    elif GRAPH == "ring":
        n, angle = 24, 2 * np.pi * np.arange(24) / 24
        edges, P = [(i, (i + 1) % 24) for i in range(24)], np.c_[np.cos(angle), np.sin(angle)]
    else:                                       # every node links to two random others of its group
        n, k = 28, np.arange(28)
        if GRAPH == "two":
            k = k % 14
        r = 0.2 + 0.2 * np.sqrt(k) if GRAPH == "two" else np.sqrt((k + 0.5) / 28)
        P = np.c_[r * np.cos(2.4 * k), r * np.sin(2.4 * k)]
        side = np.arange(28) // 14 * (GRAPH == "two")
        P[:, 0] += 2.4 * side
        edges = [(i, j) for i in range(n)
                 for j in rng.choice([j for j in range(n) if j != i and side[j] == side[i]], 2, replace=False)]
        if GRAPH == "two":                      # the bridge joins the two closest nodes
            edges.append((np.where(side == 0, P[:, 0], -9).argmax(), np.where(side == 1, P[:, 0], 9).argmin()))
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    return A, P


def hops(A, source):
    d = np.full(len(A), np.inf)
    d[source], front, step = 0, [source], 0
    while len(front):
        step += 1
        front = np.flatnonzero((A[front].sum(0) > 0) & np.isinf(d))
        d[front] = step
    return d


def resistance(A):
    """Effective resistance between all pairs, and the pseudo-inverse of the Laplacian."""
    inverse = np.linalg.pinv(np.diag(A.sum(1)) - A)
    return np.diag(inverse)[:, None] + np.diag(inverse) - 2 * inverse, inverse


def rewire(A, count):
    """Greedily add the edges that lower the total effective resistance most."""
    A, new = A.copy(), []
    for _ in range(count):
        R, inverse = resistance(A)
        squared = inverse @ inverse
        gain = (np.diag(squared)[:, None] + np.diag(squared) - 2 * squared) / (1 + R)
        gain[(A > 0) | (np.tri(len(A)) > 0)] = -1
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        A[i, j] = A[j, i] = 1
        new.append((i, j))
    return A, new


def run_layers(A, receiver, sender):
    """The matrix that turns the input into layer L, for every L."""
    B = A + np.eye(len(A))
    step = B / np.sqrt(np.outer(B.sum(1), B.sum(1)))          # GCN averaging
    top = np.sqrt(B.sum(1) / B.sum())                         # the pattern everything collapses to
    identity = M = np.eye(len(A))
    differences, share, heard = [], [], []
    for _ in range(MAX_LAYERS + 1):
        rest = M - np.outer(top, top @ M)
        differences.append((rest**2).sum() / (len(A) - 1))    # average over random inputs
        heard.append(np.maximum(M[receiver], 0) / np.maximum(M[receiver], 0).sum())
        share.append(heard[-1][sender])
        M = (1 - RESIDUAL) * step @ M + RESIDUAL * identity
    gap = 1 - np.sort(np.linalg.eigvalsh(step))[-2]
    return np.array(differences), np.array(share), np.array(heard), gap


# --- compute ------------------------------------------------------------
A, P = make_graph(np.random.default_rng(SEED))
assert np.isfinite(hops(A, 0)).all(), "this seed gives a graph in several pieces, try another"
receiver = {"two": P[:, 0].argmin(), "tree": 15, "ring": 12, "well": 27}[GRAPH]
sender = hops(A, receiver).argmax()
rewired, new_edges = rewire(A, ADDED_EDGES)
runs = {"original graph": A, f"{ADDED_EDGES} edges added": rewired}
results = {name: run_layers(M, receiver, sender) for name, M in runs.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.5), layout="constrained")
for a, (name, M) in zip(ax[0], runs.items()):
    R = resistance(M)[0]
    for i, j in np.argwhere(np.triu(M)):
        added = (i, j) in new_edges and M is rewired
        a.plot(*P[[i, j]].T, color="C2" if added else "0.6", ls="--" if added else "-",
               lw=2 if added else 0.8 + 9 * max(0, R[i, j] - 0.6), zorder=1)
    a.scatter(*P.T, c=np.sqrt(results[name][2][LAYERS]), s=110, cmap="Blues", vmin=0, edgecolor="0.5", zorder=2)
    for node, color, label in [(receiver, "C0", "receiver"), (sender, "C1", "sender")]:
        a.scatter(*P[node], s=320, facecolor="none", edgecolor=color, lw=2.5, zorder=3, label=label)
    a.set(title=f"{name}: what is heard after {LAYERS} layers", aspect="equal")
    a.axis("off")
ax[0, 0].legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.12))
for (name, (differences, share, _, _)), style in zip(results.items(), ["-", "--"]):
    layers = np.arange(MAX_LAYERS + 1)
    ax[1, 0].plot(layers, np.maximum(differences, 1e-12), style, color="C0", label=name)
    ax[1, 1].plot(layers[share > 1e-12], share[share > 1e-12], style, color="C1", label=name)
ax[1, 1].axhline(1 / len(A), color="C2", ls=":", label="equal share")
ax[1, 0].set(title="over-smoothing: differences left", xlabel="layers", yscale="log", ylim=(1e-6, 1.5))
ax[1, 1].set(title="over-squashing: the sender's share", xlabel="layers", yscale="log", ylim=(1e-8, 1))
for a in ax[1]:
    a.axvline(LAYERS, color="k", lw=1, ls=":")
    a.legend()

print(f"{GRAPH}: {len(A)} nodes, sender {hops(A, receiver)[sender]:.0f} hops away, residual link {RESIDUAL}")
for (name, (differences, share, _, gap)), M in zip(results.items(), runs.values()):
    print(f"\n{name}: spectral gap {gap:.3f}, effective resistance {resistance(M)[0][receiver, sender]:.2f}")
    for layer in sorted({2, LAYERS, 12, 40}):
        print(f"  {layer:>2} layers   differences left {differences[layer]:9.4%}   sender's share {share[layer]:9.4%}")
plt.show()
