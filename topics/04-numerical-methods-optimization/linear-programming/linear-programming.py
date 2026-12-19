"""Linear programming: simplex and interior-point methods.

Maximises the profit of a small factory in two ways: the simplex method walks
from corner to corner, the interior-point method glides through the inside.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "factory"             # factory, random polygon
PROFIT = np.array([3.0, 5.0])   # profit per unit of product 1 and 2 (0 to 10 each)
SEED = 1                        # only used by the random polygon

if PROBLEM == "factory":        # each row: hours of one machine used per unit <= hours available
    A = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]])
    b = np.array([4.0, 12.0, 18.0])
else:                           # 10 tangent lines of a quarter ellipse
    rng = np.random.default_rng(SEED)
    angle = np.pi / 2 * (np.arange(10) + 0.3 + 0.4 * rng.random(10)) / 10
    A = np.c_[np.cos(angle), np.sin(angle)]
    b = np.hypot(6.2 * A[:, 0], 7.6 * A[:, 1]) + 0.12 * rng.random(10)


def simplex(A, b, c):
    """Tableau simplex for max c@x, A@x <= b, x >= 0 (b >= 0, so the origin is a feasible start).

    Every row says: basic variable + sum(row * non-basic variables) = last column.
    The bottom row holds minus the profit gained per unit of each non-basic variable.
    """
    m, n = A.shape
    T = np.block([[A, np.eye(m), b[:, None]], [-c, np.zeros(m + 1)]])
    basis = list(range(n, n + m))                     # start: produce nothing, every slack is basic
    path = [np.zeros(n)]
    while True:
        best = (1e-9, None, None)                     # (profit gained by the move, row, column)
        for col in np.flatnonzero(T[-1, :-1] < -1e-9):
            positive = T[:-1, col] > 1e-12
            ratio = np.where(positive, T[:-1, -1] / np.where(positive, T[:-1, col], 1), np.inf)
            row = ratio.argmin()                      # the constraint that becomes tight first
            best = max(best, (-T[-1, col] * ratio[row], row, col), key=lambda move: move[0])
        if best[1] is None:                           # no edge improves the profit: optimal
            shadow_prices = T[-1, n:n + m]
            return np.array(path), shadow_prices
        _, row, col = best
        T[row] /= T[row, col]                         # pivot: the variable `col` enters the basis
        for r in range(m + 1):
            if r != row:
                T[r] -= T[r, col] * T[row]
        basis[row] = col
        x = np.zeros(n + m)
        x[basis] = T[:-1, -1]
        path.append(x[:n])


def interior_point(G, h, c, x):
    """Newton's method on t*c@x + sum(log(h - G@x)), with t multiplied by 4 again and again."""
    def barrier(x, t):
        slack = h - G @ x
        return np.inf if slack.min() <= 0 else -t * c @ x - np.log(slack).sum()

    path, newton_steps, t = [x], 0, 0.0               # t = 0: the centre of the polygon
    while True:
        for _ in range(50):
            slack = h - G @ x
            gradient = -t * c + G.T @ (1 / slack)
            hessian = (G / slack[:, None]**2).T @ G
            direction = -np.linalg.solve(hessian, gradient)
            decrease = -gradient @ direction
            if decrease / 2 < 1e-9:
                break
            step = 1.0                                # shorten the step until the barrier really goes down
            while barrier(x + step * direction, t) > barrier(x, t) - 0.25 * step * decrease and step > 1e-10:
                step /= 2
            x = x + step * direction
            newton_steps += 1
        path.append(x)
        if t and len(h) / t < 1e-6:                   # guaranteed gap m / t
            return np.array(path), newton_steps
        t = 4 * t if t else 0.05


def corners(G, h):
    """All corners of {x: G@x <= h} in 2-D: feasible crossings of two constraint lines, in angular order."""
    points = [np.linalg.solve(G[[i, j]], h[[i, j]]) for i, j in combinations(range(len(h)), 2)
              if abs(np.linalg.det(G[[i, j]])) > 1e-12]
    points = np.unique([p.round(9) + 0.0 for p in points if (G @ p <= h + 1e-9).all()], axis=0)
    centre = points.mean(0)
    return points[np.argsort(np.arctan2(*(points - centre).T[::-1]))]


# --- compute ------------------------------------------------------------
path, prices = simplex(A, b, PROFIT)
optimum = path[-1]
G, h = np.r_[A, -np.eye(2)], np.r_[b, 0, 0]           # x >= 0 written as two more rows
polygon = corners(G, h)
inner_path, newton_steps = interior_point(G, h, PROFIT, polygon.mean(0))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 8), layout="constrained")
x1 = np.linspace(-0.5, 7.5, 200)
g1, g2 = np.meshgrid(x1, np.linspace(-0.5, 9.5, 200))
ax.fill(*polygon.T, color="C0", alpha=0.15, label="feasible plans")
ax.plot(*np.r_[polygon, polygon[:1]].T, color="C0")
for row, limit in zip(A, b):
    ax.contour(g1, g2, row[0] * g1 + row[1] * g2, [limit], colors="0.75", linewidths=1)
top = PROFIT @ optimum
if top > 0:
    levels = ax.contour(g1, g2, PROFIT[0] * g1 + PROFIT[1] * g2, top * np.array([0.25, 0.5, 0.75, 1]),
                        colors="C1", linestyles=["--", "--", "--", "-"], linewidths=[1, 1, 1, 2])
    ax.clabel(levels, levels.levels[:-1], fmt="profit %.3g")
ax.plot([], [], color="0.75", lw=1, label="limit of one resource")
ax.plot(*path.T, "o-", color="C6", lw=3, ms=7, label=f"simplex: {len(path) - 1} pivots")
ax.plot(*inner_path.T, "o-", color="C2", ms=4, label=f"interior point: {newton_steps} Newton steps")
ax.plot(*optimum, "o", color="C7", ms=11, label=f"optimum: profit {top:.4g}", zorder=5)
ax.set(title=f"{PROBLEM}, profits {PROFIT[0]:g} and {PROFIT[1]:g}", xlabel="$x_1$ = units of product 1",
       ylabel="$x_2$ = units of product 2", xlim=(-0.5, 7.5), ylim=(-0.5, 9.5))
ax.grid(False)
ax.legend(loc="upper right")

print(f"optimal plan x*        ({optimum[0]:.3f}, {optimum[1]:.3f}),  profit {top:.4f}")
print("simplex path           " + " -> ".join(f"({p[0]:.3g}, {p[1]:.3g})" for p in path))
end = inner_path[-1]
print(f"interior point ends at ({end[0]:.4f}, {end[1]:.4f}) after {newton_steps} Newton steps")
print(f"shadow prices y        {np.round(prices, 3) + 0.0}")
print(f"dual value b@y         {b @ prices:.4f}")
plt.show()
