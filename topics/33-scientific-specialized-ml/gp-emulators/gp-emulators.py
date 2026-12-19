"""Gaussian process emulator: a fast stand-in for a slow simulator.

The "slow" simulator computes how far a ball flies with air drag. A Gaussian process
learns the whole map angle, speed -> distance from a few runs and says where it is unsure.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular

# --- knobs (same as on the page) ---------------------------------------
DESIGN = "lhs"            # random, lhs (Latin hypercube), seq (one by one, where most uncertain)
RUNS = 12                 # simulator runs, 4 to 40
WALL = False              # True: a wall at 25 m, so the distance has a sudden jump
SEED = 1
REPEATS = 5               # repeats behind each point of the error curves
GRID = 40
LENGTH_SCALES = [0.12, 0.2, 0.3, 0.45, 0.7, 1.1, 1.8]


def simulate(points):
    """Distance flown; points are (angle, speed) scaled to 0..1. All throws fly side by side."""
    angle, speed = np.radians(10 + 70 * points[:, 0]), 10 + 30 * points[:, 1]
    x, y, vx, vy = np.zeros(len(points)), np.zeros(len(points)), speed * np.cos(angle), speed * np.sin(angle)
    distance, h, drag = np.full(len(points), np.nan), 0.02, 0.01
    while np.isnan(distance).any():
        v = np.hypot(vx, vy)
        vx, vy = vx - h * drag * v * vx, vy - h * (9.81 + drag * v * vy)
        nx, ny = x + h * vx, y + h * vy
        flying = np.isnan(distance)
        hits = flying & WALL & (x < 25) & (nx >= 25) & (ny < 8)
        lands = flying & ~hits & (ny < 0)
        distance[hits] = 25
        distance[lands] = (x + (nx - x) * y / (y - ny + 1e-300))[lands]
        x, y = nx, ny
    return distance


def kernel(A, B, scales):
    """Similarity of settings: falls with the distance, with one length-scale per input."""
    return np.exp(-0.5 * (((A[:, None] - B[None]) / scales)**2).sum(-1))


def fit(X, y):
    """Try every pair of length-scales and keep the one with the highest marginal likelihood."""
    best = None
    for l1 in LENGTH_SCALES:
        for l2 in LENGTH_SCALES:
            L = np.linalg.cholesky(kernel(X, X, np.array([l1, l2])) + 1e-5 * np.eye(len(X)))
            z = solve_triangular(L, y - y.mean(), lower=True)
            variance = z @ z / len(X)                       # best vertical scale, in closed form
            likelihood = -0.5 * len(X) * np.log(variance) - np.log(np.diag(L)).sum()
            if best is None or likelihood > best[0]:
                best = (likelihood, X, L, z, np.array([l1, l2]), np.sqrt(variance), y.mean())
    return best[1:]


def predict(gp, points):
    X, L, z, scales, sigma, mean = gp
    w = solve_triangular(L, kernel(X, points, scales), lower=True)
    return mean + w.T @ z, sigma * np.sqrt(np.maximum(0, 1 - (w**2).sum(0)))


def latin_hypercube(n, rng):
    """Every row and every column of an n x n board gets exactly one run; keep the best spread of 30."""
    def one():
        return np.c_[(np.arange(n) + rng.random(n)) / n, (rng.permutation(n) + rng.random(n)) / n]

    def closest_pair(D):
        return (((D[:, None] - D[None])**2).sum(-1) + 9 * np.eye(n)).min()

    return max((one() for _ in range(30)), key=closest_pair)


def make_design(kind, n, rng):
    if kind == "random":
        return rng.random((n, 2))
    if kind == "lhs":
        return latin_hypercube(n, rng)
    X = latin_hypercube(4, rng)
    while len(X) < n:                                       # next run: where the emulator knows least
        X = np.r_[X, cells[[np.argmax(predict(fit(X, simulate(X)), cells)[1])]]]
    return X


# --- compute ------------------------------------------------------------
g = (np.arange(GRID) + 0.5) / GRID
cells = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
truth = simulate(cells)                                     # only possible because this simulator is cheap


def typical_error(X):
    return np.sqrt(np.mean((predict(fit(X, simulate(X)), cells)[0] - truth)**2))


X = make_design(DESIGN, RUNS, np.random.default_rng(SEED))
gp = fit(X, simulate(X))
guess, sd = predict(gp, cells)

sizes, curves = np.arange(4, 41, 6), {}
for kind in ["random", "lhs", "seq"]:
    errors = []
    for r in range(REPEATS):
        longest = make_design(kind, sizes[-1], np.random.default_rng(1000 * SEED + r))
        errors.append([typical_error(longest[:n] if kind == "seq" else make_design(
            kind, n, np.random.default_rng([SEED, r, n]))) for n in sizes])
    curves[kind] = np.exp(np.log(errors).mean(0))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["truth", "guess"], ["sd", "error"], ["curve", "curve"]], figsize=(8.5, 9),
                             height_ratios=[1, 1, 0.8], layout="constrained")
error = abs(guess - truth)
low_top = max(2, sd.max())
for key, values, top, title in [("truth", truth, truth.max(), "true distance (m)"),
                                ("guess", guess, truth.max(), f"emulator after {RUNS} runs (m)"),
                                ("sd", sd, low_top, "emulator's uncertainty (m)"),
                                ("error", error, low_top, "actual error (m)")]:
    image = ax[key].imshow(values.reshape(GRID, GRID), origin="lower", extent=(10, 80, 10, 40), aspect="auto",
                           vmin=0, vmax=top)
    fig.colorbar(image, ax=ax[key])
    ax[key].set(title=title, xlabel="launch angle (degrees)", ylabel="speed (m/s)")
    ax[key].grid(False)
    if key != "truth":
        ax[key].plot(10 + 70 * X[:, 0], 10 + 30 * X[:, 1], "o", color="C1", mec="white")
for kind, color, label in [("random", "C3", "random"), ("lhs", "C0", "Latin hypercube"),
                           ("seq", "C2", "most uncertain first")]:
    ax["curve"].semilogy(sizes, curves[kind], "o-", color=color, label=label)
ax["curve"].set(title=f"typical error (average of {REPEATS} repeats)", xlabel="simulator runs", ylabel="error (m)")
ax["curve"].legend()

print(f"typical error            {np.sqrt(np.mean(error**2)):.2f} m")
print(f"largest error            {error.max():.1f} m")
print(f"truth inside 2 sigma     {np.mean(error <= 2 * sd + 0.02):.0%}")
print(f"length-scales            angle {70 * gp[3][0]:.0f} degrees, speed {30 * gp[3][1]:.0f} m/s")
for kind in curves:
    print(f"{kind:<8} error by runs   " + "  ".join(f"{n}: {e:.2f}" for n, e in zip(sizes, curves[kind])))
plt.show()
