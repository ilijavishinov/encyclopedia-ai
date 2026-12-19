"""Isomap: unrolling a curved sheet.

Measures distances by walking between nearby points instead of cutting
straight through space, then draws a flat map with those distances.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

# --- knobs (same as on the page) ---------------------------------------
N = 350          # number of points
K = 8            # neighbours per point; try 5 and 16
VIEW = 20        # rotation of the 3-D picture in degrees
SEED = 7


def swiss_roll(rng):
    """3-D points and their position t along the roll (the angle, 1.5 pi to 4.5 pi)."""
    t = 1.5 * np.pi * (1 + 2 * rng.uniform(size=N))
    return np.c_[t * np.cos(t), 10 * rng.uniform(size=N), t * np.sin(t)], t


def pairwise(X):
    return np.sqrt(((X[:, None] - X[None])**2).sum(-1))


def neighbour_graph(D):
    """Edge lengths between neighbours, infinity where there is no edge."""
    nearest = np.argsort(D + np.diag(np.full(N, np.inf)), axis=1)[:, :K]
    G = np.full((N, N), np.inf)
    rows = np.repeat(np.arange(N), K)
    G[rows, nearest.ravel()] = D[rows, nearest.ravel()]
    G = np.minimum(G, G.T)                    # an edge counts if either end chose the other
    np.fill_diagonal(G, 0)
    return G


def shortest_paths(G):
    """Floyd-Warshall: allow one more stop-over point at a time (the same answer as Dijkstra)."""
    D = G.copy()
    for stop in range(N):
        D = np.minimum(D, D[:, stop, None] + D[stop])
    return D


def classical_mds(D):
    """Distances -> centred inner products -> coordinates from the top two eigenvectors."""
    J = np.eye(N) - 1 / N
    values, vectors = np.linalg.eigh(-0.5 * J @ D**2 @ J)
    return vectors[:, :-3:-1] * np.sqrt(np.maximum(values[:-3:-1], 0))


def pca(X):
    Xc = X - X.mean(0)
    return Xc @ np.linalg.eigh(Xc.T @ Xc)[1][:, :-3:-1]


# --- compute ------------------------------------------------------------
X, t = swiss_roll(np.random.default_rng(SEED))
straight = pairwise(X)
G = neighbour_graph(straight)
walking = shortest_paths(G)
connected = np.isfinite(walking).all()
longest = walking[np.isfinite(walking)].max()
walking[np.isinf(walking)] = 1.5 * longest    # separate pieces of the graph: just put them far apart
Y, Y_pca = classical_mds(walking), pca(X)

i, j = np.nonzero(np.triu(np.isfinite(G), 1))
jump = abs(t[i] - t[j]) > 2.5                 # edges between two layers of the roll
corr = [abs(np.corrcoef(Z[:, 0], t)[0, 1]) for Z in (Y, Y_pca)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["roll", "roll", "walk"], ["iso", "iso", "pca"]], figsize=(10.5, 8),
                             height_ratios=[1.25, 1], layout="constrained")
turn, tilt = np.radians(VIEW), 0.5
depth = -X[:, 0] * np.sin(turn) + X[:, 2] * np.cos(turn)
P = np.c_[X[:, 0] * np.cos(turn) + X[:, 2] * np.sin(turn),
          depth * np.cos(tilt) + (X[:, 1] - 5) * np.sin(tilt)]      # what the viewer sees
for here, style in [(~jump, dict(color="0.7", lw=0.6)), (jump, dict(color="C7", lw=1.8, zorder=3))]:
    ax["roll"].add_collection(LineCollection(np.stack([P[i[here]], P[j[here]]], 1), **style))
ax["roll"].scatter(*P.T, c=t, s=18, cmap="viridis", zorder=2)
ax["roll"].set(title=f"Swiss roll with its {K}-neighbour graph ({jump.sum()} red shortcuts)", aspect="equal",
               xticks=[], yticks=[])
ax["roll"].grid(False)

pairs = np.triu_indices(N, 1)
ax["walk"].scatter(straight[pairs], walking[pairs], s=1, alpha=0.1, color="C0", rasterized=True)
ax["walk"].axline((0, 0), slope=1, color="k", ls="--", lw=1, label="equal")
ax["walk"].set(title="all pairs of points", xlabel="straight-line distance",
               ylabel="walking distance in the graph")
ax["walk"].legend(loc="upper left")
for key, Z, title in [("iso", Y, "Isomap"), ("pca", Y_pca, "linear PCA")]:
    dots = ax[key].scatter(*Z.T, c=t, s=14, cmap="viridis")
    ax[key].set(title=f"{title} (same colours)", xlabel="axis 1", ylabel="axis 2")
fig.colorbar(dots, ax=ax["pca"], label="position t along the roll")

print(f"points, neighbours       {N}, {K}")
print(f"graph edges              {len(i)}")
print(f"short-circuit edges      {jump.sum()}")
print(f"graph connected          {'yes' if connected else 'no'}")
print(f"|corr(axis 1, t)|        Isomap {corr[0]:.3f}, PCA {corr[1]:.3f}")
print(f"size of the Isomap map   {np.ptp(Y[:, 0]):.1f} x {np.ptp(Y[:, 1]):.1f}   (the real sheet: 89.4 x 10)")
plt.show()
