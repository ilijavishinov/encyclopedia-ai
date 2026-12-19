"""Co-clustering & biclustering: grouping rows and columns together.

Two small experiments: spectral co-clustering finds several planted blocks in a shuffled
table, and the Cheng-Church search finds one hidden block by deleting misfits.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BLOCKS = 3            # 2 to 5 planted blocks
STRENGTH = 1.5        # 0 = no blocks at all
DELTA = 0.1           # Cheng-Church: tolerated mean squared residue
SEED = 7
ROWS, COLS = 60, 42


def block_table(rng):
    """Random positive table whose entries are larger where row group = column group."""
    r, c = rng.permutation(np.arange(ROWS) * BLOCKS // ROWS), rng.permutation(np.arange(COLS) * BLOCKS // COLS)
    popularity = np.outer(rng.uniform(0.5, 1.5, ROWS), rng.uniform(0.5, 1.5, COLS))
    return popularity * rng.exponential(size=(ROWS, COLS)) * (1 + STRENGTH * (r[:, None] == c)), r, c


def k_means(P, k, rng, starts=12):
    best = (np.inf, None)
    for _ in range(starts):
        C = P[[rng.integers(len(P))]]
        while len(C) < k:
            d = ((P[:, None] - C) ** 2).sum(-1).min(1)
            C = np.vstack([C, P[rng.choice(len(P), p=d / d.sum())]])
        for _ in range(40):
            label = ((P[:, None] - C) ** 2).sum(-1).argmin(1)
            C = np.array([P[label == j].mean(0) if (label == j).any() else C[j] for j in range(k)])
        best = min(best, (((P - C[label]) ** 2).sum(), label), key=lambda pair: pair[0])
    return best[1]


def spectral_coclustering(A, k, rng):
    """Dhillon (2001): rows and columns get positions in the same space, then k-means."""
    dr, dc = A.sum(1), A.sum(0)
    U, S, Vt = np.linalg.svd(A / np.sqrt(np.outer(dr, dc)), full_matrices=False)
    rows, cols = U / np.sqrt(dr)[:, None] * np.sqrt(A.sum()), Vt.T / np.sqrt(dc)[:, None] * np.sqrt(A.sum())
    use = slice(1, 1 + max(1, int(np.ceil(np.log2(k)))))       # skip the trivial first vector
    label = k_means(np.vstack([rows[:, use], cols[:, use]]), k, rng)
    return label[:ROWS], label[ROWS:], rows[:, 1:3], cols[:, 1:3], S


def hidden_table(rng):
    """Noise with one 18 x 14 block of the form row effect + column effect."""
    rows, cols = rng.permutation(ROWS)[:18], rng.permutation(COLS)[:14]
    B = rng.normal(0, 1.1, (ROWS, COLS))
    B[np.ix_(rows, cols)] = 0.75 * (rng.normal(size=(18, 1)) + rng.normal(size=14)) + rng.normal(0, 0.25, (18, 14))
    return B, rows, cols


def squared_residues(B, I, J):
    """Misfit of every entry of the FULL table to the additive pattern of the block I x J."""
    row, col = B[:, J].mean(1, keepdims=True), B[I].mean(0)
    return (B - row - col + B[np.ix_(I, J)].mean()) ** 2


def cheng_church(B, delta):
    I, J, history = np.arange(ROWS), np.arange(COLS), []
    while True:
        R = squared_residues(B, I, J)[np.ix_(I, J)]
        history.append(R.mean())
        if R.mean() <= delta or min(len(I), len(J)) < 3:
            break
        if R.mean(1).max() >= R.mean(0).max():                 # delete the single worst row or column
            I = np.delete(I, R.mean(1).argmax())
        else:
            J = np.delete(J, R.mean(0).argmax())
    for _ in range(3):                                         # take back everything that fits after all
        R = squared_residues(B, I, J)
        J = np.union1d(J, np.flatnonzero(R[I].mean(0) <= R[np.ix_(I, J)].mean()))
        R = squared_residues(B, I, J)
        I = np.union1d(I, np.flatnonzero(R[:, J].mean(1) <= R[np.ix_(I, J)].mean()))
    return I, J, history


def adjusted_rand(a, b):
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    pairs = lambda m: (m * (m - 1) / 2).sum()
    rows, cols = pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * cols / pairs(np.array([len(a)]))
    return (pairs(table) - expected) / ((rows + cols) / 2 - expected)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
A, true_r, true_c = block_table(rng)
zr, zc, map_r, map_c, S = spectral_coclustering(A, BLOCKS, rng)
B, hidden_rows, hidden_cols = hidden_table(rng)
I, J, history = cheng_church(B, DELTA)
block = B[np.ix_(I, J)]
I, J = I[np.argsort(-block.mean(1))], J[np.argsort(-block.mean(0))]
row_order = np.r_[I, np.setdiff1d(np.arange(ROWS), I)]
col_order = np.r_[J, np.setdiff1d(np.arange(COLS), J)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(10.5, 8), layout="constrained")
ax[0, 0].imshow(A, vmax=4, aspect="auto")
ax[0, 0].set_title("table as it arrives")
ax[0, 1].imshow(A[np.ix_(np.argsort(zr, kind="stable"), np.argsort(zc, kind="stable"))], vmax=4, aspect="auto")
ax[0, 1].set_title("reordered by co-clustering")
x = y = -0.5
for k in range(BLOCKS):
    w, h = (zc == k).sum(), (zr == k).sum()
    ax[0, 1].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=f"C{k}", lw=3))
    x, y = x + w, y + h
for k in range(BLOCKS):
    ax[0, 2].plot(*map_r[zr == k].T, "o", color=f"C{k}", ms=5)
    ax[0, 2].plot(*map_c[zc == k].T, "x", color=f"C{k}", ms=6, mew=2)
ax[0, 2].set(title="joint map: rows (o), columns (x)", xlabel="2nd singular vector", ylabel="3rd singular vector")
ax[1, 0].imshow(B, cmap="RdBu_r", vmin=-2.6, vmax=2.6, aspect="auto")
ax[1, 0].set_title("a table with one hidden block")
ax[1, 1].imshow(B[np.ix_(row_order, col_order)], cmap="RdBu_r", vmin=-2.6, vmax=2.6, aspect="auto")
ax[1, 1].add_patch(plt.Rectangle((-0.5, -0.5), len(J), len(I), fill=False, ec="C2", lw=3))
ax[1, 1].set_title("block found by Cheng-Church")
ax[1, 2].plot(history)
ax[1, 2].axhline(DELTA, color="C1", ls="--", label="tolerated misfit")
ax[1, 2].set(title="misfit of the remaining block", xlabel="rows and columns deleted", ylim=(0, None))
ax[1, 2].legend()
for a in ax[:, :2].flat:
    a.set(xticks=[], yticks=[])
    a.grid(False)

print(f"co-clustering: rows ARI {adjusted_rand(zr, true_r):.2f}, columns ARI {adjusted_rand(zc, true_c):.2f}")
print("singular values:", *S[:BLOCKS + 2].round(2))
print(f"Cheng-Church: block of {len(I)} x {len(J)}, misfit {squared_residues(B, I, J)[np.ix_(I, J)].mean():.3f}")
print(f"  true rows found {np.isin(I, hidden_rows).sum()} of 18, true columns {np.isin(J, hidden_cols).sum()} of 14, "
      f"wrong picks {(~np.isin(I, hidden_rows)).sum() + (~np.isin(J, hidden_cols)).sum()}")
plt.show()
