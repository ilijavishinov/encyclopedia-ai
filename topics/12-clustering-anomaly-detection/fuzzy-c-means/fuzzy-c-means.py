"""Fuzzy c-means: graded memberships.

Every point belongs to every cluster with a share between 0 and 1. The script
alternates between memberships and weighted means, and compares with k-means.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "blobs"      # blobs, butterfly, outliers
FUZZIFIER = 2.0        # m > 1: near 1 = hard like k-means, large = everything equally shared
CLUSTERS = 3           # use 2 for butterfly and outliers
SPREAD = 0.2
TEST_POINT = (0.02, 0.1)
SEED = 3


def make_data(rng):
    def blob(n, x, y):
        return rng.normal([x, y], SPREAD, (n, 2))
    if DATASET == "blobs":
        return np.vstack([blob(70, -0.6, -0.4), blob(70, 0.6, -0.4), blob(70, 0, 0.6)])
    if DATASET == "outliers":
        return np.vstack([blob(60, -0.6, -0.3), blob(60, 0.6, -0.3), [[-0.05, 1.5], [0, 1.6], [0.06, 1.52]]])
    wing = [(3, -2), (3, 0), (3, 2), (2, -1), (2, 0), (2, 1), (1, 0)]     # Bezdek's butterfly: 15 points
    return 0.33 * np.array([(-x, y) for x, y in wing] + [(0, 0)] + wing, float)


def sq_dist(X, V):
    return ((X[:, None] - V) ** 2).sum(-1) + 1e-12


def memberships(X, V, m):
    """Share of each centre, from distance ratios only. Rows sum to 1."""
    d = sq_dist(X, V)
    w = (d.min(1, keepdims=True) / d) ** (1 / (m - 1))
    return w / w.sum(1, keepdims=True)


def start_centres(X, c, rng):
    V = X[[rng.integers(len(X))]]
    while len(V) < c:
        d = sq_dist(X, V).min(1)
        V = np.vstack([V, X[rng.choice(len(X), p=d / d.sum())]])
    return V


def fuzzy_c_means(X, c, m, rng, tol=1e-4):
    V = start_centres(X, c, rng)
    path = [V]
    for _ in range(300):
        W = memberships(X, V, m) ** m
        V = (W.T @ X) / W.sum(0)[:, None]        # weighted average of ALL points
        path.append(V)
        if np.linalg.norm(path[-1] - path[-2], axis=1).max() < tol:
            break
    return V, np.array(path)


def k_means(X, c, rng, starts=8):
    best = (np.inf, None)
    for _ in range(starts):
        V = start_centres(X, c, rng)
        for _ in range(40):
            label = sq_dist(X, V).argmin(1)
            V = np.array([X[label == j].mean(0) if (label == j).any() else V[j] for j in range(c)])
        best = min(best, (sq_dist(X, V).min(1).sum(), V), key=lambda pair: pair[0])
    return best[1]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = make_data(rng)
V, path = fuzzy_c_means(X, CLUSTERS, FUZZIFIER, rng)
U = memberships(X, V, FUZZIFIER)
hard = k_means(X, CLUSTERS, rng)

fuzzifiers = np.array([1.05, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6])
coefficients = []
for m in fuzzifiers:
    Um = memberships(X, fuzzy_c_means(X, CLUSTERS, m, rng)[0], m)
    coefficients.append((Um**2).sum(1).mean())

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["line", "pc"]], figsize=(9, 8), height_ratios=[1.7, 1], layout="constrained")
rgb = np.array([plt.matplotlib.colors.to_rgb(f"C{j}") for j in range(CLUSTERS)])
lo, hi = X.min(0) - 0.35, X.max(0) + 0.35
gx, gy = np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 160)
grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
tint = 0.35 * memberships(grid, V, FUZZIFIER) @ rgb + 0.65              # colours mixed in proportion to membership
ax["map"].imshow(tint.reshape(160, 200, 3), origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]))
ax["map"].scatter(*X.T, c=np.clip(U @ rgb, 0, 1), s=22, edgecolor="white", lw=0.5)
for j in range(CLUSTERS):
    ax["map"].plot(*path[:, j].T, color="k", lw=1, alpha=0.6)
ax["map"].scatter(*V.T, s=150, c=rgb, edgecolor="k", lw=1.8, label="fuzzy centre")
ax["map"].plot(*hard.T, "x", color="0.35", ms=9, mew=2.5, label="k-means centre")
ax["map"].axhline(TEST_POINT[1], color="0.4", ls=":", lw=1)
ax["map"].grid(False)
ax["map"].set_title(f"colour = membership (m = {FUZZIFIER})")
ax["map"].legend(loc="upper right")

line = memberships(np.c_[gx, np.full(200, TEST_POINT[1])], V, FUZZIFIER)
for j in range(CLUSTERS):
    ax["line"].plot(gx, line[:, j], color=f"C{j}")
ax["line"].axhline(1 / CLUSTERS, color="0.6", ls="--", lw=1)
ax["line"].axvline(TEST_POINT[0], color="k", ls=":", lw=1)
ax["line"].set(title="memberships along the dotted line", xlabel="x", ylim=(0, 1.03))
ax["pc"].plot(fuzzifiers, coefficients, "o-")
ax["pc"].axhline(1 / CLUSTERS, color="0.6", ls="--", lw=1, label="1/c: completely fuzzy")
ax["pc"].set(title="partition coefficient (1 = hard)", xlabel="fuzzifier m", ylim=(0, 1.03))
ax["pc"].legend()

shift = np.sqrt(sq_dist(V, hard).min(1)).mean()
print(f"converged after {len(path) - 1} iterations")
print("test point's memberships:", "  ".join(f"{u:.0%}" for u in memberships(np.array([TEST_POINT]), V, FUZZIFIER)[0]))
print(f"partition coefficient     {(U**2).sum(1).mean():.3f}")
print(f"average largest share     {U.max(1).mean():.0%}")
print(f"shift from k-means        {shift:.3f}")
if DATASET == "outliers":
    print("outlier memberships:", *np.round(U[-3:], 2).tolist())
if DATASET == "butterfly":
    print(f"middle point: {U[7].round(3)}, centres at x = {V[:, 0].round(2)}, k-means {hard[:, 0].round(2)}")
plt.show()
