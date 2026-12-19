"""Diffusion maps: distances measured by a random walk.

Turns data points into a random walk, lets "ink" spread from one point, and
uses the eigenvectors of the walk as new coordinates for all points.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "two rooms"   # two rooms, spiral, ring
STEPS = 100          # number of random steps t
STEP_SIZE = 0.15     # square root of the bandwidth epsilon (page: 0.12 for the spiral, 0.2 for the ring)
ALPHA = 0.0          # density correction: 0 = none, 1 = remove the sampling density completely
SEED = 3
N_COORDS = 12

rng = np.random.default_rng(SEED)


def make_data():
    """Points plus three landmarks A, B, C whose distances are compared."""
    if DATA == "two rooms":
        rooms = [np.c_[s * 0.75 + rng.uniform(-0.5, 0.5, 105), 1.5 * rng.uniform(-0.5, 0.5, 105)] for s in (-1, 1)]
        corridor = np.c_[np.linspace(-0.225, 0.225, 10), rng.normal(-0.5, 0.03, 10)]
        X, marks = np.vstack([*rooms, corridor]), [(-0.32, 0.6), (0.32, 0.6), (-1.15, 0.1)]
    elif DATA == "spiral":
        angle = np.sqrt(9 + 160 * (np.arange(240) + rng.uniform(size=240)) / 240)
        X = 0.088 * angle[:, None] * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.02, (240, 2))
        next_arm = 60 + np.argmin(np.linalg.norm(X[60:] - X[20], axis=1))
        marks = X[[20, next_arm, 45]]
    else:  # ring with most points near the top
        u = rng.uniform(size=20_000)
        u = u[rng.uniform(size=u.size) < 0.12 + 0.88 * np.exp(-((u - 0.25) ** 2) / 0.012)][:240]
        X = np.c_[np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)] + rng.normal(0, 0.015, (240, 2))
        marks = [(1, 0), (-1, 0), (0, 1)]
    return X, [int(np.argmin(np.linalg.norm(X - m, axis=1))) for m in marks]


def diffusion_map(X, step_size, alpha):
    """Transition matrix P, its long-run distribution, and its eigenvalues and eigenvectors."""
    squared = ((X[:, None] - X[None]) ** 2).sum(-1)
    K = np.exp(-squared / step_size**2)
    density = K.sum(1)
    K = K / np.outer(density, density) ** alpha
    d = K.sum(1)
    P, stationary = K / d[:, None], d / d.sum()
    # P is not symmetric, but this matrix is, and it has the same eigenvalues
    lam, U = np.linalg.eigh(K / np.sqrt(np.outer(d, d)))
    order = np.argsort(lam)[::-1][:N_COORDS + 1]
    return P, stationary, lam[order].clip(0, 1), U[:, order] / np.sqrt(stationary)[:, None]


# --- compute ------------------------------------------------------------
X, (A, B, C) = make_data()
P, stationary, lam, psi = diffusion_map(X, STEP_SIZE, ALPHA)
coords = lam[1:] ** STEPS * psi[:, 1:]              # drop the constant first eigenvector
after_t = np.linalg.matrix_power(P, STEPS)          # row i: where a walker from i is after t steps


def exact_distance(i, j):
    return np.sqrt(((after_t[i] - after_t[j]) ** 2 / stationary).sum())


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["few", "ink", "ink"], ["map", "map", "weights"]], figsize=(9, 7),
                             layout="constrained")
for key, t in [("few", max(1, STEPS // 10)), ("ink", STEPS)]:
    ink = np.linalg.matrix_power(P, t)[A] / stationary
    ax[key].scatter(*X.T, c=np.sqrt(ink), s=22, vmin=0, edgecolor="0.8", lw=0.3)
    ax[key].scatter(*X[A], s=110, facecolor="none", edgecolor="C1", lw=2)
    ax[key].set(title=f"ink from A after {t} steps", aspect="equal")
ax["map"].scatter(*coords[:, :2].T, c=np.sqrt(after_t[A] / stationary), s=22, vmin=0, edgecolor="0.8", lw=0.3)
ax["map"].set(title=f"diffusion map, t = {STEPS}", xlabel=r"$\lambda_1^t\psi_1$", ylabel=r"$\lambda_2^t\psi_2$")
for key, points in [("ink", X), ("map", coords[:, :2])]:
    for name, i in zip("ABC", (A, B, C)):
        ax[key].annotate(name, points[i], xytext=(6, 5), textcoords="offset points", weight="bold", size=13)
k = np.arange(1, N_COORDS + 1)
ax["weights"].bar(k, lam[1:], color="0.75", label="one step")
ax["weights"].bar(k, lam[1:] ** STEPS, color="C2", label=f"after {STEPS} steps")
ax["weights"].set(title="weight of coordinate k", xlabel="k", ylim=(0, 1.2))
ax["weights"].legend(loc="upper right", ncols=2)

print(f"eigenvalues 1 and 2           {lam[1]:.4f}, {lam[2]:.4f}")
print(f"straight-line distance        A-B {np.linalg.norm(X[A] - X[B]):.2f}   A-C {np.linalg.norm(X[A] - X[C]):.2f}")
for label, dist in [(f"diffusion distance, {N_COORDS} coords", lambda i, j: np.linalg.norm(coords[i] - coords[j])),
                    ("diffusion distance, walkers", exact_distance)]:
    print(f"{label:<29} A-B {dist(A, B):.2f}   A-C {dist(A, C):.2f}")
print(f"coordinates above weight 0.1  {(lam[1:] ** STEPS > 0.1).sum()}")
if DATA == "two rooms":
    print(f"ink that reached the other room  {after_t[A][X[:, 0] > 0].sum():.1%}")
plt.show()
