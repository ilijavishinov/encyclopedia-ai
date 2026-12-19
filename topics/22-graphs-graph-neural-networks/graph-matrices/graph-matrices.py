"""Graphs & their matrices.

Writes a small graph as adjacency, Laplacian and random-walk matrices, reads facts
about the graph off them, and compares dense with sparse (CSR) storage.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "bridge"   # bridge, star, ring, islands, complete, path
STEPS = 2          # k in A^k and P^k
START = 5          # node whose random walk is drawn (1 = first node)
LOG10_NODES = 6    # size marked in the storage plot: 10^6 nodes
LINKS_PER_NODE = 20


def ring(nodes):
    return list(zip(nodes, np.roll(nodes, -1)))


def circle(n, cx=0.0, cy=0.0, r=1.0):
    angle = 2 * np.pi * np.arange(n) / n
    return np.c_[cx + r * np.sin(angle), cy + r * np.cos(angle)]


GRAPHS = {  # name: (positions, list of links)
    "bridge": (np.r_[circle(5, -1.05, 0, 0.8), circle(5, 1.05, 0, 0.8)],
               ring(range(5)) + [(0, 2), (1, 3)] + ring(range(5, 10)) + [(5, 7), (6, 9), (1, 9)]),
    "star": (np.r_[[[0, 0]], circle(8)], [(0, i) for i in range(1, 9)]),
    "ring": (circle(10), ring(range(10))),
    "islands": (np.r_[circle(3, -1.2, 0.5, 0.45), circle(4, 0.9, 0.45, 0.55),
                      [[-0.9, -0.95], [0, -0.75], [0.9, -0.95]]],
                ring(range(3)) + ring(range(3, 7)) + [(3, 5), (7, 8), (8, 9)]),
    "complete": (circle(8), [(i, j) for i in range(8) for j in range(i + 1, 8)]),
    "path": (np.c_[np.linspace(-1.3, 1.3, 9), 0.35 * np.sin(1.1 * np.arange(9))],
             [(i, i + 1) for i in range(8)]),
}


def to_csr(A):
    """Keep only the nonzeros: where each row starts, and the column of every link."""
    row_pointer = np.r_[0, np.cumsum((A != 0).sum(1))]
    column_index = np.nonzero(A)[1]
    return row_pointer, column_index


# --- build the matrices -------------------------------------------------
pos, links = GRAPHS[GRAPH]
n, m = len(pos), len(links)
A, B = np.zeros((n, n)), np.zeros((n, m))
for e, (i, j) in enumerate(links):
    A[i, j] = A[j, i] = 1
    B[i, e], B[j, e] = -1, 1            # the direction of each link is arbitrary
degree = A.sum(1)
L = np.diag(degree) - A
P = A / degree[:, None]
walks = np.linalg.matrix_power(A, STEPS)
walker = np.linalg.matrix_power(P, STEPS)
assert np.allclose(L, B @ B.T)          # the Laplacian is also B B^T

# --- facts about the graph ----------------------------------------------
triangles = np.trace(A @ A @ A) / 6
pieces = int((np.linalg.eigvalsh(L) < 1e-9).sum())
spanning_trees = np.linalg.det(L[1:, 1:])   # Kirchhoff: delete any one row and column
row_pointer, column_index = to_csr(A)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "walks", "laplacian"], ["walker", "storage", "storage"]],
                             figsize=(11, 7), layout="constrained")
p = walker[START - 1]
for i, j in links:
    ax["graph"].plot(*pos[[i, j]].T, color="0.6", lw=1.5, zorder=1)
ax["graph"].scatter(*pos.T, s=330, c=p, cmap="Blues", vmin=0, vmax=p.max(), edgecolor="0.4", zorder=2)
ax["graph"].scatter(*pos[START - 1], s=330, facecolor="none", edgecolor="C7", lw=2.5, zorder=3)
for i, xy in enumerate(pos):
    color = "w" if p[i] > 0.55 * p.max() else "k"
    ax["graph"].text(*xy, i + 1, ha="center", va="center", color=color, zorder=4)
ax["graph"].set(title=f"walker from node {START} after {STEPS} steps", aspect="equal")
ax["graph"].margins(0.15)
ax["graph"].axis("off")

for key, M, title, cmap in [("walks", walks, f"$A^{{{STEPS}}}$: number of {STEPS}-step walks", "Blues"),
                            ("laplacian", L, "Laplacian $L = D - A$", "RdBu_r")]:
    top = abs(M).max()
    ax[key].imshow(M, cmap=cmap, vmin=0 if cmap == "Blues" else -top, vmax=top)
    for (i, j), v in np.ndenumerate(M):
        color = "w" if abs(v) > 0.6 * top else "k"
        ax[key].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color=color)
    ax[key].set_title(title)
    ax[key].set_xticks(range(n), range(1, n + 1))
    ax[key].set_yticks(range(n), range(1, n + 1))
    ax[key].grid(False)

nodes = np.arange(1, n + 1)
ax["walker"].bar(nodes, p, label=f"after {STEPS} steps")
ax["walker"].plot(nodes, degree / degree.sum(), "k.", ms=9, label="share of all link ends (degree)")
ax["walker"].set(title="where is the walker?", xlabel="node", ylabel="probability", xticks=nodes,
                 ylim=(0, 1.35 * p.max()))
ax["walker"].legend(loc="upper right")

size = np.logspace(1, 9, 200)
dense = 4 * size**2                                                            # 4-byte values
sparse = 8 * size * np.minimum(LINKS_PER_NODE, size) + 8 * (size + 1)          # value + column, row starts
ax["storage"].loglog(size, dense, color="C1", label="dense table")
ax["storage"].loglog(size, sparse, color="C0", label=f"CSR, {LINKS_PER_NODE} links per node")
ax["storage"].axvline(10**LOG10_NODES, color="k", ls=":")
ax["storage"].axhline(16e9, color="0.6", ls="--", label="16 GB")
ax["storage"].set(title="memory needed", xlabel="number of nodes", ylabel="bytes")
ax["storage"].legend()

big = 10**LOG10_NODES
print(f"graph             {GRAPH}: {n} nodes, {m} links, density {2 * m / (n * (n - 1)):.0%}")
print(f"triangles         {triangles:.0f}")
print(f"connected pieces  {pieces} (zero eigenvalues of L)")
print(f"spanning trees    {spanning_trees:.0f}")
print(f"CSR row pointer   {' '.join(map(str, row_pointer))}")
print(f"CSR columns       {' '.join(str(c + 1) for c in column_index)}")
csr_bytes = 8 * big * min(LINKS_PER_NODE, big) + 8 * (big + 1)
print(f"{big:,.0f} nodes   dense {4 * big**2 / 1e12:.3g} TB, CSR {csr_bytes / 1e9:.3g} GB")
plt.show()
