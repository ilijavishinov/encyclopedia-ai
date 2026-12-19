"""Topological data analysis: persistent homology of a point cloud.

Grows the scale r from zero, records when pieces merge and when loops appear
and are filled in, and draws the complex, the barcode and the diagram.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

# --- knobs (same as on the page) ---------------------------------------
SCALE = 0.6        # distance r at which points are joined (left picture)
SHAPE = "ring"     # "ring", "eight" (two rings), "arc" (open ring), "blobs" or "disc"
POINTS = 40
NOISE = 0.08
STRAY = 0          # stray points inside the hole
SEED = 1

rng = np.random.default_rng(SEED)


def make_data():
    n = POINTS
    u = (np.arange(n) + 0.7 * rng.uniform(size=n)) / n
    if SHAPE == "ring":
        X = np.c_[np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)]
    elif SHAPE == "arc":
        a = 0.7 + (2 * np.pi - 1.4) * u
        X = np.c_[np.cos(a), np.sin(a)]
    elif SHAPE == "eight":
        side = np.where(np.arange(n) < n / 2, -0.8, 0.8)
        X = np.c_[side + 0.62 * np.cos(4 * np.pi * u), 0.62 * np.sin(4 * np.pi * u)]
    elif SHAPE == "blobs":
        X = np.array([[-1, -0.7], [1, -0.7], [0, 1]])[np.arange(n) % 3] + 0.18 * rng.normal(size=(n, 2))
    else:
        radius, a = 1.15 * np.sqrt(rng.uniform(size=n)), rng.uniform(0, 2 * np.pi, n)
        X = np.c_[radius * np.cos(a), radius * np.sin(a)]
    X = X + NOISE * rng.normal(size=X.shape)
    radius, a = 0.45 * np.sqrt(rng.uniform(size=STRAY)), rng.uniform(0, 2 * np.pi, STRAY)
    size, centre = (0.6, np.where(np.arange(STRAY) % 2, 0.8, -0.8)) if SHAPE == "eight" else (1, 0)
    return np.r_[X, np.c_[centre + size * radius * np.cos(a), size * radius * np.sin(a)]]


def persistence(X):
    """Vietoris-Rips persistence modulo 2. Returns merge scales of pieces, (birth, death, edges) of loops, triangles."""
    n = len(X)
    dist = np.linalg.norm(X[:, None] - X[None], axis=2)
    reach = dist.max(1).min()                  # beyond this scale one point is joined to all others: no holes left
    i, j = np.triu_indices(n, 1)
    keep = np.flatnonzero(dist[i, j] <= reach)
    keep = keep[np.argsort(dist[i, j][keep])]
    edges = list(zip(i[keep].tolist(), j[keep].tolist()))
    length = dist[i, j][keep]
    number = {}
    for k, (a, b) in enumerate(edges):
        number[a, b] = number[b, a] = k

    piece, merges = list(range(n)), []         # pieces: an edge between two pieces merges them
    for k, (a, b) in enumerate(edges):
        if piece[a] != piece[b]:
            merges.append(length[k])
            old, new = piece[a], piece[b]
            piece = [new if p == old else p for p in piece]

    # Loops: every triangle is a column of three edges, stored as the bits of one integer. Adding columns is XOR.
    pivots, loops, triangles = {}, [], []
    for k, (a, b) in enumerate(edges):         # each triangle enters together with its longest edge k
        for c in range(n):
            e, f = number.get((a, c), k), number.get((b, c), k)
            if e >= k or f >= k:
                continue
            triangles.append((length[k], a, b, c))
            column = 1 << k | 1 << e | 1 << f
            while column and (low := column.bit_length() - 1) in pivots:
                column ^= pivots[low]
            if column:                         # the triangle fills the loop that was born with edge "low"
                pivots[low] = column
                if length[k] > length[low]:
                    loops.append((length[low], length[k], [edges[q] for q in range(low + 1) if column >> q & 1]))
    return np.array(merges), sorted(loops, key=lambda h: h[0] - h[1]), triangles, edges, length


# --- compute ------------------------------------------------------------
X = make_data()
merges, loops, triangles, edges, length = persistence(X)
alive = [h for h in loops if h[0] <= SCALE < h[1]]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cloud", "diagram"], ["bars", "bars"]], figsize=(9, 7.8), height_ratios=[1.5, 1],
                             layout="constrained")
a = ax["cloud"]
a.add_collection(PolyCollection([X[list(t[1:])] for t in triangles if t[0] <= SCALE], facecolor="#bcd7f5"))
a.add_collection(LineCollection([X[list(e)] for e, d in zip(edges, length) if d <= SCALE], colors="0.5", lw=0.6))
for x in X:
    a.add_patch(plt.Circle(x, SCALE / 2, color="C0", alpha=0.08, lw=0))
colors = ["C1", "C2", "C3", "C4", "C6"]
for h in alive[:5]:
    a.add_collection(LineCollection([X[list(e)] for e in h[2]], colors=colors[loops.index(h) % 5], lw=3))
a.plot(*X.T, "k.", ms=6, zorder=3)
a.set(title=f"complex at scale r = {SCALE}", aspect="equal", xticks=[], yticks=[], xlim=(-1.8, 1.8), ylim=(-1.8, 1.8))
a.grid(False)

top = 2.3
ax["diagram"].plot([0, top], [0, top], "--", color="0.6")
ax["diagram"].scatter(np.zeros(len(merges)), merges, s=18, color="C0", label="pieces")
ax["diagram"].scatter([h[0] for h in loops], [h[1] for h in loops], s=32, color="C1", label="loops")
ax["diagram"].set(title="persistence diagram", xlabel="birth", ylabel="death", aspect="equal", ylim=(-0.05, top))
ax["diagram"].legend(loc="lower right")

longest = np.sort(merges)[::-1][:16]
ax["bars"].barh(range(len(longest) + 1), np.r_[top, longest], color="C0", label="pieces")
for row, h in enumerate(loops[:10], len(longest) + 2):
    ax["bars"].barh(row, h[1] - h[0], left=h[0], color=colors[(row - len(longest) - 2) % 5])
ax["bars"].axvline(SCALE, color="k", ls="--")
ax["bars"].invert_yaxis()
ax["bars"].set(title="barcode: pieces (blue) and loops (other colours)", xlabel="scale r", yticks=[], xlim=(0, top))

print(f"scale {SCALE}: pieces {1 + (merges > SCALE).sum()}, open loops {len(alive)}")
print("last merges of pieces at", " ".join(f"{m:.2f}" for m in longest[:3]))
print("longest loops (birth-death)", " ".join(f"{b:.2f}-{d:.2f}" for b, d, _ in loops[:3]) or "none")
plt.show()
