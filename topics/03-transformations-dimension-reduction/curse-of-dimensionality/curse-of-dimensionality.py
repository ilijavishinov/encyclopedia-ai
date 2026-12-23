"""The curse of dimensionality: distances, neighbourhoods and k-NN as features are added.

Draws n random points with 1000 coordinates and looks at the first d of them for growing d: how pairwise
distances concentrate, how big a "local" neighbourhood must be, and how k-NN fails once noise features dominate.
"""
from math import lgamma, log, pi

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DIST = "uniform"   # "uniform" (on [0, 1]) or "gauss" (standard normal) coordinates
N = 300            # points
R = 0.10           # share of the data a neighbourhood must hold
SEED = 1
DIMS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
N_TEST, K = 200, 5  # k-NN: test points and neighbours
SHOW = [2, 10, 100, 1000]  # dimensions shown as histograms

rng = np.random.default_rng(SEED)
draw = rng.random if DIST == "uniform" else rng.standard_normal
X, T = draw((N, max(DIMS))), draw((N_TEST, max(DIMS)))
mid = 0.5 if DIST == "uniform" else 0.0
y_train, y_test = X[:, 0] > mid, T[:, 0] > mid   # one useful feature, all others are noise


def sq_dists(A, B):
    """All squared Euclidean distances between the rows of A and B."""
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


iu = np.triu_indices(N, 1)
stats = {}
for d in DIMS:
    D2 = sq_dists(X[:, :d], X[:, :d])
    D = np.sqrt(D2)
    np.fill_diagonal(D, np.nan)
    nearest, farthest = np.nanmin(D, 1), np.nanmax(D, 1)
    pair2 = D2[iu]
    # 5-NN vote on the test points
    nb = np.argsort(sq_dists(T[:, :d], X[:, :d]), axis=1)[:, :K]
    pred = y_train[nb].sum(1) > K / 2
    stats[d] = dict(dist=D[iu], ratio=np.mean(nearest / farthest), rel2=pair2.std() / pair2.mean(),
                    acc=np.mean(pred == y_test))

theory = (lambda d: np.sqrt(7 / (5 * d))) if DIST == "uniform" else (lambda d: np.sqrt(2 / d))
dd = np.logspace(0, 3, 200)
shell = 1 - 0.95 ** dd                            # ball: volume in the outer 5% of the radius
ball =np.exp([(v / 2) * log(pi) - v * log(2) - lgamma(v / 2 + 1) for v in dd])  # cube: share inside the ball

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for i, d in enumerate(SHOW):
    s = stats[d]
    ax[0, 0].hist(s["dist"] / s["dist"].mean(), bins=np.linspace(0, 3, 121), color=f"C{i}", alpha=0.6,
                  weights=np.full(len(s["dist"]), 1 / len(s["dist"])), label=f"d = {d}")
ax[0, 0].set(xlabel="distance ÷ mean distance", ylabel="share of pairs", title="Pairwise distances concentrate")
ax[0, 0].legend()

ax[0, 1].semilogx(DIMS, [stats[d]["ratio"] for d in DIMS], "o-", color="C0", label="nearest ÷ farthest (measured)")
ax[0, 1].semilogx(DIMS, [stats[d]["acc"] for d in DIMS], "o-", color="C2", label="5-NN accuracy, 1 useful feature")
ax[0, 1].axhline(0.5, color="0.6", ls="--", lw=1, label="coin flip")
ax[0, 1].set(xlabel="dimension d", ylim=(0, 1.02), title="Nearest = farthest, and k-NN fails")
ax[0, 1].legend()

ax[1, 0].semilogx(dd, R ** (1 / dd), color="C3", label=f"edge of a cube holding {R:.0%}")
ax[1, 0].semilogx(dd, shell, color="C4", label="ball: volume in the outer 5% shell")
ax[1, 0].semilogx(dd, ball, color="C6", label="cube: volume inside the inscribed ball")
ax[1, 0].set(xlabel="dimension d", ylabel="share", ylim=(0, 1.02), title="Neighbourhoods and volume (exact)")
ax[1, 0].legend()

ax[1, 1].loglog(DIMS, [stats[d]["rel2"] for d in DIMS], "o", color="C0", label="measured")
ax[1, 1].loglog(dd, theory(dd), color="k", lw=1, label="formula")
ax[1, 1].set(xlabel="dimension d", ylabel="sd ÷ mean", title="Spread of squared distances ~ 1/√d")
ax[1, 1].legend()

print(f"{DIST} coordinates, n = {N}")
print("    d   nearest/farthest   sd/mean of d² (formula)   edge for R   5-NN accuracy")
for d in DIMS:
    s = stats[d]
    print(f"{d:5d}   {s['ratio']:14.3f}   {s['rel2']:8.3f} ({theory(d):.3f})   {R ** (1 / d):12.3f}   {s['acc']:11.1%}")
plt.show()
