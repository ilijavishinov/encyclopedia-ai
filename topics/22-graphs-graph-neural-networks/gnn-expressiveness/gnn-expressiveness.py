"""Expressive power of graph networks: the WL test and sum, mean, max aggregation.

Runs colour refinement on pairs of graphs, then sends the same pairs through
graph networks with random weights. If random weights cannot separate a pair in
any round, the architecture cannot.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PAIR = "star vs path"   # any key of PAIRS
FEATURE = "none"        # extra node feature: none, triangles, random
ROUNDS = 5
SEED = 1                # random network weights (and random node features)


def ring(n, first=0):
    return [(first + i, first + (i + 1) % n) for i in range(n)]


def star(*types):
    """A centre (node 0) whose neighbours have the given types."""
    return len(types) + 1, [(0, i + 1) for i in range(len(types))], [0, *types]


def torus(linked):
    """16 nodes on a 4 x 4 grid that wraps around; linked(dx, dy) decides who is joined."""
    nodes = [(a, b) for a in range(4) for b in range(4)]
    edges = [(i, j) for i, (a, b) in enumerate(nodes) for j, (c, d) in enumerate(nodes[:i])
             if linked((a - c) % 4, (b - d) % 4)]
    return 16, edges, [0] * 16


def plain(n, edges):
    return n, edges, [0] * n


PAIRS = {  # name: (graph 1, graph 2, compare only node 0?)
    "star vs path": (plain(4, [(0, 1), (0, 2), (0, 3)]), plain(4, [(0, 1), (1, 2), (2, 3)]), False),
    "2 vs 3 equal": (star(1, 1), star(1, 1, 1), True),
    "same shares": (star(1, 2), star(1, 1, 2, 2), True),
    "other shares": (star(1, 1, 2), star(1, 2, 2), True),
    "new kind": (star(1, 1, 1), star(1, 1, 2), True),
    "6-ring vs 2 triangles": (plain(6, ring(6)), plain(6, ring(3) + ring(3, 3)), False),
    "decalin vs bicyclopentyl": (plain(10, ring(6) + [(0, 6), (6, 7), (7, 8), (8, 9), (9, 1)]),
                                 plain(10, ring(5) + ring(5, 5) + [(0, 5)]), False),
    "prism vs K3,3": (plain(6, ring(3) + ring(3, 3) + [(0, 3), (1, 4), (2, 5)]),
                      plain(6, [(i, j) for i in range(3) for j in range(3, 6)]), False),
    "rook vs Shrikhande": (torus(lambda x, y: (x == 0) != (y == 0)),
                           torus(lambda x, y: (x == 0 and y % 2) or (y == 0 and x % 2) or (x == y and x % 2)), False),
}


def prepare(graph, feature, rng):
    """Adjacency matrix and start features: one-hot node type plus one extra number."""
    n, edges, types = graph
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    extra = {"none": np.zeros(n), "triangles": np.diag(A @ A @ A) / 2, "random": rng.uniform(size=n)}[feature]
    return A, np.c_[np.eye(3)[types], extra]


def wl_colours(A, X, rounds):
    """Colour refinement. hash() gives every new combination its own name."""
    colour = [hash(tuple(x)) for x in X.round(9)]
    history = [colour]
    for _ in range(rounds):
        colour = [hash((colour[v], *sorted(colour[u] for u in np.flatnonzero(A[v])))) for v in range(len(A))]
        history.append(colour)
    return history


def gnn_vectors(A, X, rounds, how):
    """h' = tanh(W (1.3 z_v + AGG z_u) + b), z = tanh(P h + p), with random W, b, P, p."""
    rng, H, history = np.random.default_rng(SEED), X, [X]
    for _ in range(rounds):
        Z = np.tanh(H @ rng.normal(0, 0.7, (H.shape[1], 8)) + rng.normal(0, 0.7, 8))
        if how == "max":
            together = np.array([Z[row > 0].max(0) for row in A])
        else:
            together = A @ Z / (A.sum(1, keepdims=True) if how == "mean" else 1)
        H = np.tanh((1.3 * Z + together) @ rng.normal(0, 0.45, (8, 8)) + rng.normal(0, 0.5, 8))
        history.append(H)
    return history


def told_apart(pair, how, feature):
    """First round in which the two graphs (or the two centre nodes) look different, else None."""
    g1, g2, centre = pair
    rng = np.random.default_rng(SEED)
    (A1, X1), (A2, X2) = prepare(g1, feature, rng), prepare(g2, feature, rng)
    if how == "WL":
        for t, (a, b) in enumerate(zip(wl_colours(A1, X1, ROUNDS), wl_colours(A2, X2, ROUNDS))):
            if (a[0] != b[0]) if centre else (sorted(a) != sorted(b)):
                return t
        return None
    for t, (a, b) in enumerate(zip(gnn_vectors(A1, X1, ROUNDS, how), gnn_vectors(A2, X2, ROUNDS, how))):
        difference = a[0] - b[0] if centre else a.sum(0) - b.sum(0)
        if np.linalg.norm(difference) > 1e-8:
            return t
    return None


# --- all pairs, all methods ---------------------------------------------
methods = [("max", FEATURE), ("mean", FEATURE), ("sum", FEATURE), ("WL", FEATURE), ("sum", "triangles")]
table = [[told_apart(pair, how, feature) for pair in PAIRS.values()] for how, feature in methods]
names = [how if f == "none" else f"{how} + {f}" for how, f in methods]

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9.5, 7), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1])
axes = top.subplots(1, 4)
pair = PAIRS[PAIR]
prepared = [prepare(g, FEATURE, np.random.default_rng(SEED + i)) for i, g in enumerate(pair[:2])]
colours = [wl_colours(A, X, ROUNDS) for A, X in prepared]
for a, (t, which) in zip(axes, [(0, 0), (0, 1), (2, 0), (2, 1)]):
    t = min(t, ROUNDS)
    palette = {c: i for i, c in enumerate(dict.fromkeys(colours[0][t] + colours[1][t]))}
    A = prepared[which][0]
    angle = np.pi / 2 + 2 * np.pi * np.arange(len(A)) / len(A)
    P = np.c_[np.cos(angle), np.sin(angle)]
    for i, j in np.argwhere(np.triu(A)):
        a.plot(*P[[i, j]].T, color="0.6", lw=1.2, zorder=1)
    a.scatter(*P.T, s=180, color=[f"C{palette[c] % 10}" for c in colours[which][t]], edgecolor="white", zorder=2)
    a.set(title=f"graph {which + 1}, WL colours\nafter {t} rounds", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    a.axis("off")
board = bottom.subplots()
for r, row in enumerate(table):
    for c, t in enumerate(row):
        board.add_patch(plt.Rectangle((c, r), 0.94, 0.92, color="C7" if t is None else "C2", alpha=0.2 if t is None else 0.4))
        board.text(c + 0.47, r + 0.46, "same" if t is None else f"round {t}", ha="center", va="center", fontsize=8.5)
board.set(xlim=(0, len(PAIRS)), ylim=(len(table), 0), title="round in which the two graphs are told apart")
board.set_xticks(np.arange(len(PAIRS)) + 0.47, [p.replace(" vs ", "\nvs ") for p in PAIRS], fontsize=7.5)
board.set_yticks(np.arange(len(table)) + 0.46, names)
board.grid(False)

print(f"{'told apart in round':<26}" + "".join(f"{n:>17}" for n in names))
for c, name in enumerate(PAIRS):
    print(f"{name:<26}" + "".join(f"{'never' if row[c] is None else row[c]:>17}" for row in table))
plt.show()
