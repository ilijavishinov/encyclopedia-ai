"""Graph similarity & isomorphism.

Compares two small graphs: quick checks that do not depend on node names, the exact graph
edit distance (smallest number of changes), and the assignment shortcut for larger graphs.
"""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

# --- knobs (same as on the page) ---------------------------------------
PAIR = "same graph"   # same graph, ring and triangles, cubes, star and square, molecules, different size
CHANGES = 0           # random node pairs of the right graph whose link is switched
ROUNDS = 2            # rounds of colour refinement for the similarity
SEED = 1

rng = np.random.default_rng(SEED)
ring = lambda n, first=0: [(first + i, first + (i + 1) % n) for i in range(n)]
molecule = lambda at: (ring(6) + [(0, 6), (at, 7)], "CCCCCCOC")    # a ring with OH at 0 and CH3 at `at`
CUBE = ring(4) + ring(4, 4) + [(i, i + 4) for i in range(4)]
WIRED = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5), (5, 6), (6, 7), (2, 6), (3, 5), (1, 7)]
BOW = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]
PAIRS = {             # (links, node types) of the two graphs
    "same graph": ((WIRED, "C" * 8), (WIRED, "C" * 8)),
    "ring and triangles": ((ring(6), "C" * 6), (ring(3) + ring(3, 3), "C" * 6)),
    "cubes": ((CUBE, "C" * 8), (ring(8) + [(i, i + 4) for i in range(4)], "C" * 8)),
    "star and square": (([(0, i) for i in range(1, 5)], "C" * 5), (ring(4), "C" * 5)),
    "molecules": (molecule(1), molecule(3)),
    "different size": ((BOW, "C" * 6), (BOW + [(4, 6), (6, 7)], "C" * 8)),
}


def graph(links, types, size):
    """Adjacency matrix and node types, filled up with empty nodes ("-") to the given size."""
    A = np.zeros((size, size), int)
    for i, j in links:
        A[i, j] = A[j, i] = 1
    return A, np.array(list(types.ljust(size, "-")))


def cost(G, H, m):
    """Disagreements if node i of G corresponds to node m[i] of H."""
    (A, a), (B, b) = G, H
    return np.sum(a != b[m]) + abs(A - B[np.ix_(m, m)]).sum() // 2


def assignment(G, H):
    """Shortcut: compare nodes one by one (type, degree, neighbours' degrees) and solve an assignment problem."""
    def profile(A):
        return -np.sort(-A * A.sum(0), axis=1)            # degrees of the neighbours, largest first
    (A, a), (B, b) = G, H
    price = (a[:, None] != b) + abs(A.sum(1)[:, None] - B.sum(1)) / 2
    price = price + 0.1 * abs(profile(A)[:, None] - profile(B)[None]).sum(2)
    return linear_sum_assignment(price)[1]


def improve(G, H, m):
    """Swap the partners of two nodes as long as that helps."""
    m, best, start = m.copy(), cost(G, H, m), None
    while best != start:
        start = best
        for i, j in zip(*np.triu_indices(len(m), 1)):
            m[[i, j]] = m[[j, i]]
            c = cost(G, H, m)
            if c < best:
                best = c
            else:
                m[[i, j]] = m[[j, i]]
    return m


def edit_distance(G, H):
    """Exact: try matchings node by node, give up a branch that cannot beat the best one."""
    (A, a), (B, b) = G, H
    order = np.argsort(-A.sum(1), kind="stable").tolist()
    best = {"m": improve(G, H, assignment(G, H)), "steps": 0}
    best["cost"] = cost(G, H, best["m"])
    A_, B_, links_a, links_b = A.tolist(), B.tolist(), A.sum() // 2, B.sum() // 2

    def go(partner, so_far, seen_a, seen_b):
        # the links not looked at yet differ at least by their number
        if so_far + abs((links_a - seen_a) - (links_b - seen_b)) >= best["cost"]:
            return
        if len(partner) == len(order):
            best.update(m=np.array([partner[i] for i in range(len(order))]), cost=so_far)
            return
        i, options = order[len(partner)], []
        for j in set(range(len(order))) - set(partner.values()):
            u, v = [A_[i][k] for k in partner], [B_[j][x] for x in partner.values()]
            options.append((int(a[i] != b[j]) + sum(p != q for p, q in zip(u, v)), j, sum(u), sum(v)))
        for c, j, u, v in sorted(options):
            best["steps"] += 1
            go({**partner, i: j}, so_far + c, seen_a + u, seen_b + v)
    go({}, 0, 0, 0)
    return best


def colours(graphs, rounds):
    """Weisfeiler-Leman colour refinement on several graphs at once; counts per graph and round."""
    c, counts = [list(types) for _, types in graphs], []
    for _ in range(rounds + 1):
        counts.append([Counter(x for x in col if x != "-") for col in c])
        c = [[(col[i], tuple(sorted(str(col[j]) for j in np.flatnonzero(A[i])))) if col[i] != "-" else "-"
              for i in range(len(col))] for (A, _), col in zip(graphs, c)]
        names = {s: f"{k:02d}" for k, s in enumerate(sorted({x for col in c for x in col if x != "-"}, key=str))}
        c = [[names.get(x, "-") for x in col] for col in c]
    return counts


def wl_similarity(G, H, rounds):
    dot = lambda p, q: sum(p[k] * q[k] for k in p)
    k = [np.sum([dot(c[i], c[j]) for c in colours([G, H], rounds)]) for i, j in [(0, 1), (0, 0), (1, 1)]]
    return k[0] / np.sqrt(k[1] * k[2])


def switch_links(A, how_many):
    i, j = np.triu_indices(len(A), 1)
    pick = rng.permutation(len(i))[:how_many]
    A = A.copy()
    A[i[pick], j[pick]] = A[j[pick], i[pick]] = 1 - A[i[pick], j[pick]]
    return A


# --- compute ------------------------------------------------------------
(links_g, types_g), (links_h, types_h) = PAIRS[PAIR]
size = max(len(types_g), len(types_h))
G, H = graph(links_g, types_g, size), graph(links_h, types_h, size)
shuffle = rng.permutation(len(types_h)).tolist() + list(range(len(types_h), size))
H = switch_links(H[0], CHANGES)[np.ix_(shuffle, shuffle)], H[1][shuffle]        # new names for the right graph
result = edit_distance(G, H)
m = result["m"]

REPEATS, table = 12, np.zeros((11, 4))                    # experiment with a known number of changes
for _ in range(REPEATS):
    A = np.zeros((7, 7), int)
    while A.sum() < 20:                                   # 10 random links
        i, j = rng.choice(7, 2, replace=False)
        A[i, j] = A[j, i] = 1
    for changes in range(11):
        p, c = rng.permutation(7), np.array(["C"] * 7)
        g, h = (A, c), (switch_links(A, changes)[np.ix_(p, p)], c)
        rough = assignment(g, h)
        table[changes] += np.array([cost(g, h, rough), cost(g, h, improve(g, h, rough)), edit_distance(g, h)["cost"],
                                    wl_similarity(g, h, 2)]) / REPEATS

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["left", "right"], ["plot", "plot"]], figsize=(9, 7.5), height_ratios=[1.4, 1],
                             layout="constrained")
angle = np.pi / 2 - 2 * np.pi * np.arange(size) / size
X = np.c_[np.cos(angle), np.sin(angle)]
back = np.argsort(m)                                      # partner in G of every node of H
for key, (A, types), (B, _), partner, only in [("left", G, H, m, "C7"), ("right", H, G, back, "C2")]:
    for i, j in np.argwhere(np.triu(A)):
        both = B[partner[i], partner[j]]
        ax[key].plot(*X[[i, j]].T, color="0.6" if both else only, lw=1.5 if both else 4, zorder=1)
    for i in np.flatnonzero(types != "-"):
        name = i if key == "left" else partner[i]
        ax[key].scatter(*X[i], s=330, color=f"C{name % 8}", zorder=2)
        ax[key].text(*X[i], types[i] if types[i] not in "C-" else name + 1, color="w", weight="bold",
                     ha="center", va="center")
    ax[key].axis("equal")
    ax[key].axis("off")
ax["left"].set_title("left graph (red: links to remove)")
ax["right"].set_title("right graph (green: links to add)")
for line, color, label in [(table[:, 0], "C1", "approximation: assignment"), (table[:, 1], "C2", "assignment + swaps"),
                           (table[:, 2], "C0", "exact edit distance")]:
    ax["plot"].plot(range(11), line, "o-", color=color, label=label)
ax["plot"].plot([0, 10], [0, 10], "--", color="0.6", label="changes made")
ax["plot"].set(title="random graphs with 7 nodes", xlabel="random changes made", ylabel="distance")
ax["plot"].legend()

degrees = [np.sort(A[types != "-"].sum(1))[::-1] for A, types in (G, H)]
eigen = [np.linalg.eigvalsh(A[np.ix_(t != "-", t != "-")])[::-1].round(2) + 0.0 for A, t in (G, H)]
split = [c[0] != c[1] for c in colours([G, H], size)]
print(f"pair               {PAIR}, {CHANGES} random changes")
print(f"degrees            {degrees[0]} {degrees[1]}")
print(f"eigenvalues        {eigen[0]}\n                   {eigen[1]}")
print(f"colour refinement  {'differ after round ' + str(split.index(True)) if any(split) else 'no difference'}")
print(f"edit distance      {result['cost']} ({result['steps']} search steps)" + (" = same graph" if result["cost"] == 0 else ""))
rough = assignment(G, H)
print(f"approximation      {cost(G, H, rough)} by assignment, {cost(G, H, improve(G, H, rough))} after swaps")
print(f"WL similarity      {wl_similarity(G, H, ROUNDS):.0%} ({ROUNDS} rounds)")
plt.show()
