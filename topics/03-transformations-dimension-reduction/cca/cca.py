"""Canonical correlation analysis (CCA).

Two noisy views share one faint signal. CCA finds the feature weights in each
view that agree most, and the script checks the result on the true population.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRUE_CORR = 0.8      # correlation of the shared signal between the views
NOISE = 3.0          # loudness of the private noise in each view (the signal has size 1)
N = 200              # samples
JUNK = 10            # useless features added to each view
RIDGE = 0.0          # regularisation
SEED = 3
SIGNAL_ANGLE = (0.5, 2.2)   # direction (radians) in which the signal hides in view 1 and view 2

rng = np.random.default_rng(SEED)


def make_views():
    """Feature pair = signal along one direction, loud private noise at right angles to it, then junk."""
    shared = rng.normal(size=N)
    views = []
    for angle in SIGNAL_ANGLE:
        signal = np.sqrt(TRUE_CORR) * shared + np.sqrt(1 - TRUE_CORR) * rng.normal(size=N)
        private = NOISE * rng.normal(size=N)
        along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        views.append(np.c_[np.outer(signal, along) + np.outer(private, across), rng.normal(size=(N, JUNK))])
    return views


def population_covariances():
    """The exact covariances behind make_views: what infinitely many samples would give."""
    p = 2 + JUNK
    directions = [np.r_[np.cos(a), np.sin(a), np.zeros(JUNK)] for a in SIGNAL_ANGLE]
    across = [np.r_[-np.sin(a), np.cos(a), np.zeros(JUNK)] for a in SIGNAL_ANGLE]
    within = []
    for d, o in zip(directions, across):
        S = np.eye(p)
        S[:2, :2] = 0
        within.append(S + np.outer(d, d) + NOISE**2 * np.outer(o, o))
    return *within, TRUE_CORR * np.outer(*directions)


def covariances(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return X.T @ X / len(X), Y.T @ Y / len(X), X.T @ Y / len(X)


def inverse_sqrt(S):
    lam, V = np.linalg.eigh(S)
    return V / np.sqrt(np.maximum(lam, 1e-9)) @ V.T


def cca(X, Y, ridge=0.0):
    """Whiten both views; the SVD of what is left gives the weights, one pair per column."""
    Sxx, Syy, Sxy = covariances(X, Y)
    Wx, Wy = inverse_sqrt(Sxx + ridge * np.eye(len(Sxx))), inverse_sqrt(Syy + ridge * np.eye(len(Syy)))
    U, _, Vt = np.linalg.svd(Wx @ Sxy @ Wy)
    return Wx @ U, Wy @ Vt.T


def correlation(a, b, Sxx, Syy, Sxy):
    """Correlation of a'x and b'y for weight vectors (or for matching columns of weight matrices)."""
    cross = np.einsum("i...,ij,j...->...", a, Sxy, b)
    return cross / np.sqrt(np.einsum("i...,ij,j...->...", a, Sxx, a) * np.einsum("i...,ij,j...->...", b, Syy, b))


# --- compute ------------------------------------------------------------
X, Y = make_views()
small = covariances(X[:, :2], Y[:, :2])             # only the two informative features of each view
a2, b2 = (W[:, 0] for W in cca(X[:, :2], Y[:, :2]))
pca_a, pca_b = (np.linalg.eigh(S)[1][:, -1] for S in small[:2])

A, B = cca(X, Y, RIDGE)
pairs = min(5, A.shape[1])
fitted = correlation(A[:, :pairs], B[:, :pairs], *covariances(X, Y))
new_data = correlation(A[:, :pairs], B[:, :pairs], *population_covariances())

angles = np.linspace(0, np.pi, 91)
d = np.array([np.cos(angles), np.sin(angles)])
landscape = np.array([correlation(np.repeat(d[:, [i]], 91, 1), d, *small) for i in range(91)])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["x", "y", "map"], ["pca", "cca", "bars"]], figsize=(10, 6.6), layout="constrained")
reach = 3 * max(1, NOISE)
for key, view, w_pca, w_cca, color in [("x", X, pca_a, a2, "C0"), ("y", Y, pca_b, b2, "C2")]:
    ax[key].scatter(*view[:, :2].T, s=8, alpha=0.5, color=color)
    for w, c, name in [(w_pca, "0.3", "PCA"), (w_cca, "C1", "CCA")]:
        tip = 0.75 * reach * w / np.linalg.norm(w)
        ax[key].plot([-tip[0], tip[0]], [-tip[1], tip[1]], color=c, lw=2.5, label=name)
    ax[key].set(title=f"view {'1' if key == 'x' else '2'}", xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal")
    ax[key].legend(loc="lower right")
image = ax["map"].imshow(landscape.T, origin="lower", extent=(0, 180, 0, 180), cmap="RdBu_r", vmin=-1, vmax=1)
ax["map"].plot(*(np.degrees(np.arctan2(w[1], w[0])) % 180 for w in (a2, b2)), "o", ms=10, mfc="none", mec="k", mew=2)
ax["map"].set(title="correlation by direction (ring: CCA)", xlabel="angle in view 1", ylabel="angle in view 2")
ax["map"].grid(False)
fig.colorbar(image, ax=ax["map"], shrink=0.8)
for key, a, b in [("pca", pca_a, pca_b), ("cca", a2, b2)]:
    s, t = X[:, :2] @ a, Y[:, :2] @ b
    ax[key].scatter((s - s.mean()) / s.std(), (t - t.mean()) / t.std(), s=8, alpha=0.6, color="C6")
    ax[key].set(title=f"projected on {key.upper()}: corr {correlation(a, b, *small):.2f}", aspect="equal",
                xlabel="view 1", ylabel="view 2")
k = np.arange(pairs) + 1
ax["bars"].bar(k - 0.2, fitted, 0.38, label="fitted data")
ax["bars"].bar(k + 0.2, new_data, 0.38, label="new data")
ax["bars"].axhline(TRUE_CORR, color="k", ls="--", lw=1.2, label="truth (pair 1)")
ax["bars"].set(title=f"all features, {JUNK} junk per view", xlabel="canonical pair", ylim=(min(-0.15, new_data.min()), 1.5))
ax["bars"].legend(loc="upper right")

print(f"along the two top PCA axes  {abs(correlation(pca_a, pca_b, *small)):.2f}")
print(f"CCA, informative features   {correlation(a2, b2, *small):.2f}   (truth {TRUE_CORR})")
print(f"CCA, with junk, pair 1      fitted {fitted[0]:.2f}, new data {new_data[0]:.2f}")
print(f"CCA, with junk, pair 2      fitted {fitted[1]:.2f}, new data {new_data[1]:.2f}")
plt.show()
