"""Constrained optimization: Lagrange multipliers and the KKT conditions.

Finds the lowest point of a quadratic bowl inside a disk, reads off the
multipliers from the force balance, and checks that they predict how the
optimal value changes when the fence moves.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CONSTRAINT = "inequality"  # inequality (inside the disk), equality (on the circle), disk + ceiling
RADIUS = 1.0               # r (0.3 to 2)
CENTER = np.array([1.4, 1.1])  # the unconstrained minimum of f (the point you drag on the page)
CEILING = 0.45             # second constraint x2 <= 0.45, only used by "disk + ceiling"

c, s = np.cos(0.5), np.sin(0.5)
Q = np.array([[c, -s], [s, c]]) @ np.diag([1.0, 3.0]) @ np.array([[c, s], [-s, c]])  # a rotated bowl


def f(x):
    """Works for one point (2,) or many points (..., 2)."""
    d = x - CENTER
    return 0.5 * np.sum((d @ Q) * d, axis=-1)


def allowed(x, r, tol=1e-9):
    if CONSTRAINT == "equality":
        return abs(np.sum(x**2, -1) - r**2) < tol
    inside = np.sum(x**2, -1) <= r**2 + tol
    return inside & (x[..., 1] <= CEILING + tol) if CONSTRAINT == "disk + ceiling" else inside


def lowest_on_curve(curve, lo, hi, r):
    """Lowest allowed point of a curve t -> (x1, x2): a grid that zooms in on its best point."""
    for _ in range(12):
        t = np.linspace(lo, hi, 721)
        points = curve(t)
        best = np.argmin(np.where(allowed(points, r), f(points), np.inf))
        step = t[1] - t[0]
        lo, hi = max(t[best] - 2 * step, t[0]), min(t[best] + 2 * step, t[-1])
    return points[best]


def solve(r):
    """The optimum is the centre itself, or it lies on the fence."""
    if allowed(CENTER, r):
        return CENTER.copy()
    candidates = [lowest_on_curve(lambda t: r * np.c_[np.cos(t), np.sin(t)], 0, 2 * np.pi, r)]
    if CONSTRAINT == "disk + ceiling" and r > CEILING:
        half = np.sqrt(r**2 - CEILING**2)
        candidates.append(lowest_on_curve(lambda t: np.c_[t, np.full(len(t), CEILING)], -half, half, r))
    return min(candidates, key=f)


def multipliers(x, r):
    """Solve grad f + sum(lambda_i * grad g_i) = 0 over the constraints that are tight at x."""
    grad_f = Q @ (x - CENTER)
    grad_g = np.array([2 * x, [0.0, 1.0]])                # disk: |x|^2 - r^2 <= 0, ceiling: x2 - 0.45 <= 0
    tight = np.array([abs(x @ x - r**2) < 1e-6,
                      CONSTRAINT == "disk + ceiling" and abs(x[1] - CEILING) < 1e-6])
    lam = np.zeros(2)                                     # an untouched fence does not push
    if tight.any():
        lam[tight] = np.linalg.lstsq(grad_g[tight].T, -grad_f, rcond=None)[0]
    return lam, grad_f, grad_g


# --- compute ------------------------------------------------------------
x = solve(RADIUS)
lam, grad_f, grad_g = multipliers(x, RADIUS)
radii = np.linspace(0.3, 2, 120)
best_value = np.array([f(solve(r)) for r in radii])
slope = 0.0 - 2 * RADIUS * lam[0]   # df*/dr, because the fence is |x|^2 <= b with b = r^2

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.6), width_ratios=[1.25, 1], layout="constrained")
g1, g2 = np.meshgrid(np.linspace(-2.2, 2.2, 300), np.linspace(-2, 2, 300))
values = f(np.stack([g1, g2], -1))
left.contour(g1, g2, values, [0.02, 0.1, 0.25, 0.5, 0.8, 1.2, 1.8, 2.6, 3.6, 5], colors="0.75", linewidths=1)
if f(x) > 1e-12:
    left.contour(g1, g2, values, [f(x)], colors="C1", linestyles="--")
angle = np.linspace(0, 2 * np.pi, 400)
ring = RADIUS * np.c_[np.cos(angle), np.sin(angle)]
if CONSTRAINT == "disk + ceiling":
    ring[:, 1] = np.minimum(ring[:, 1], CEILING)
left.plot(*ring.T, color="C0", lw=3 if CONSTRAINT == "equality" else 1.5, label="constraint")
if CONSTRAINT != "equality":
    left.fill(*ring.T, color="C0", alpha=0.15)
pulls = [(-grad_f, "C1", r"$-\nabla f$: downhill pull")]
if lam[0] != 0:
    pulls.append((-lam[0] * grad_g[0], "C0", r"$-\lambda\nabla g$: the fence pushes back"))
if lam[1] != 0:
    pulls.append((-lam[1] * grad_g[1], "C2", r"$-\lambda_2\nabla g_2$: the ceiling pushes back"))
length = np.linalg.norm(grad_f)
for force, color, name in pulls if length > 1e-9 else []:
    left.quiver(*x, *(0.9 * force / length), color=color, angles="xy", scale_units="xy", scale=1, width=0.009,
                zorder=3, label=name)
left.plot(*CENTER, "k+", ms=12, mew=2, label="unconstrained minimum")
left.plot(*x, "o", color="C7", ms=8, zorder=4, label="constrained optimum x*")
left.set(title=f"{CONSTRAINT}, r = {RADIUS:g}", xlabel="$x_1$", ylabel="$x_2$", aspect="equal",
         xlim=(-2.2, 2.2), ylim=(-2, 2))
left.grid(False)
fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=3)

right.plot(radii, best_value, color="C7", label="f*(r): best value for each radius")
near = np.array([-0.3, 0.3])
right.plot(RADIUS + near, f(x) + near * slope, "C0--", label=r"slope $-2r\lambda$ from the multiplier")
right.plot(RADIUS, f(x), "o", color="C7")
right.set(title="sensitivity: the multiplier is a price", xlabel="radius r", ylabel="optimal value",
          ylim=(-0.05, 1.05 * best_value.max() + 0.05))
right.legend(loc="upper right")

print(f"x* = ({x[0]:.3f}, {x[1]:.3f}),  f(x*) = {f(x):.4f}")
print(f"lambda (disk/circle)  {lam[0]:.4f}")
if CONSTRAINT == "disk + ceiling":
    print(f"lambda2 (ceiling)     {lam[1]:.4f}")
slack = abs(x @ x - RADIUS**2)
print(f"distance to the fence |g(x*)| = {slack:.3f}, lambda * g = {abs(lam[0]) * slack:.3f} (always 0)")
print(f"force balance         |grad f + sum lambda grad g| = {np.linalg.norm(grad_f + lam @ grad_g):.1e}")
change = f(solve(RADIUS + 0.05)) - f(x)
print(f"grow r by 0.05        predicted change {0.05 * slope:+.3f}, actual {change:+.3f}")
plt.show()
