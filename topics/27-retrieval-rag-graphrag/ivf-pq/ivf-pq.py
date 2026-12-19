"""Product quantization & IVF: search a few cells, store vectors as short codes.

Builds an inverted file with product-quantized residuals in NumPy, shows one
vector with its code and distance table, and measures recall with and without re-ranking.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CELLS = 32        # number of cells (nlist)
PROBE = 4         # cells searched (nprobe)
PIECES = 8        # pieces per vector m: 4, 8 or 16
BITS = 4          # bits per piece b, 2 to 6
RERANK = 50       # candidates re-ranked with the full vectors
K = 10
SEED = 5
N, DIM, QUERIES = 4000, 32, 40

rng = np.random.default_rng(SEED)


def sq_dist(A, B):
    """All squared distances between the rows of A and the rows of B."""
    return np.maximum((A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1), 0)


def kmeans(X, k, steps=8):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(steps):
        nearest = sq_dist(X, C).argmin(1)
        for c in range(k):
            if (nearest == c).any():
                C[c] = X[nearest == c].mean(0)
    return C


# --- data: 40 groups, coordinates correlated through 6 hidden factors ----
centres, mixing = rng.normal(size=(40, DIM)), 0.4 * rng.normal(size=(6, DIM))
everything = (centres[rng.integers(0, 40, N + QUERIES)] + rng.normal(size=(N + QUERIES, 6)) @ mixing
              + 0.15 * rng.normal(size=(N + QUERIES, DIM)))
docs, queries = everything[:N], everything[N:]
exact = sq_dist(queries, docs)
truth = np.argsort(exact, axis=1)[:, :K]

# --- index: cells, then one small catalogue per piece of the residual ----
cells = kmeans(docs, CELLS)
cell_of = sq_dist(docs, cells).argmin(1)
residual = (docs - cells[cell_of]).reshape(N, PIECES, -1)
books = np.stack([kmeans(residual[:, j], 2**BITS) for j in range(PIECES)])       # piece, codeword, numbers
codes = np.stack([sq_dist(residual[:, j], books[j]).argmin(1) for j in range(PIECES)], axis=1)
decoded = books[np.arange(PIECES), codes]


def distance_table(query, cell):
    """Squared distance from every piece of the query residual to every codeword."""
    r = (query - cells[cell]).reshape(PIECES, 1, -1)
    return ((r - books) ** 2).sum(-1)


# --- search -------------------------------------------------------------
approx = np.empty_like(exact)                       # distance from the codes: sum of table entries
for q in range(QUERIES):
    tables = np.stack([distance_table(queries[q], c) for c in range(CELLS)])
    approx[q] = tables[cell_of[:, None], np.arange(PIECES), codes].sum(1)
cell_rank = np.argsort(np.argsort(sq_dist(queries, cells), axis=1), axis=1)[:, cell_of]


def recall(probe):
    """Recall with full vectors in the probed cells, with codes only, and after re-ranking; share scanned."""
    inside = cell_rank < probe
    full = np.argsort(np.where(inside, exact, np.inf), axis=1)[:, :K]
    candidates = np.argsort(np.where(inside, approx, np.inf), axis=1)[:, :RERANK]
    order = np.argsort(np.take_along_axis(exact, candidates, 1), axis=1)[:, :K]
    reranked = np.take_along_axis(candidates, order, 1)
    hits = [np.mean([len(set(a) & set(t)) / K for a, t in zip(found, truth)])
            for found in (full, candidates[:, :K], reranked)]
    return [*hits, inside.mean()]


probes = sorted({p for p in (1, 2, 4, 8, 16, 32, 64) if p <= CELLS} | {CELLS})
curves = np.array([recall(p) for p in probes])
mine = recall(min(PROBE, CELLS))

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 8), height_ratios=[1, 1, 1.6], layout="constrained")
i = truth[0, 0]                                     # the true nearest vector of query 1
width = DIM // PIECES
top.bar(np.arange(DIM) + 0.5, residual[i].ravel(), 0.7, label="residual: vector minus its cell centre")
top.hlines(decoded[i].ravel(), np.arange(DIM) + 0.05, np.arange(DIM) + 0.95, color="C1", lw=2.5, label="decoded from its code")
top.set(xlim=(0, DIM), xticks=np.arange(0, DIM + 1, width), xticklabels=[],
        title="code: " + "  ".join(f"#{c}" for c in codes[i]))
top.legend(loc="lower right", fontsize=7.5)
table = distance_table(queries[0], cell_of[i])
middle.imshow(np.sqrt(table.T), aspect="auto", extent=(0, DIM, 2**BITS, 0))
for j, c in enumerate(codes[i]):
    middle.add_patch(plt.Rectangle((j * width + 0.05, c), width - 0.1, 1, fill=False, ec="C1", lw=2))
middle.set(ylabel="codeword", xticks=[], title=f"distance table of query 1 (dark = far): marked entries add up to "
           f"{table[np.arange(PIECES), codes[i]].sum():.1f}, exact {exact[0, i]:.1f}")
middle.grid(False)
for column, color, lw, name in [(0, "C2", 6, "cells only, full vectors"), (1, "C3", 2, "cells + codes"),
                                (2, "C0", 2, f"cells + codes + re-rank top {RERANK}")]:
    bottom.plot(probes, curves[:, column], "o-", color=color, lw=lw, alpha=0.5 if lw > 2 else 1, ms=4, label=name)
bottom.axvline(PROBE, color="k", ls=":", lw=1)
bottom.set_xscale("log", base=2)
bottom.set(xlabel="cells searched (nprobe)", ylabel=f"recall@{K}", ylim=(0, 1.04), xticks=probes, xticklabels=probes)
bottom.legend(loc="lower right")

print(f"recall@{K}          {mine[0]:.0%} cells only, {mine[1]:.0%} with codes, {mine[2]:.0%} re-ranked")
print(f"vectors scanned    {mine[3]:.1%}")
print(f"bytes per vector   {4 * DIM} -> {PIECES * BITS / 8:g}")
print(f"coding error       {((residual - decoded) ** 2).sum() / (residual**2).sum():.0%} of the residual")
plt.show()
