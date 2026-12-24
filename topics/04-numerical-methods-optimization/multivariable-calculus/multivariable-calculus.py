"""Gradients, Hessians and Taylor models on a 2-D surface, and the steps they imply.

At a point the script computes the gradient, the Hessian and its eigen-decomposition, draws the quadratic
Taylor model, and compares repeated gradient steps with repeated Newton steps.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUN = "valley"     # "bowl", "valley", "cubic" or "egg"
X0 = None          # starting point, None = the page's default for this surface
ETA = 0.02         # gradient step size
GD_STEPS, NEWTON_STEPS = 100, 6

SURF = {   # f, gradient, Hessian (fxx, fxy, fyy), plot box, default start, contour spacing exponent
    "bowl": (lambda x, y: 0.5 * (x ** 2 + 2 * x * y + 6 * y ** 2), lambda x, y: np.array([x + y, x + 6 * y]),
             lambda x, y: (1.0, 1.0, 6.0), (-2.2, 2.2, -1.6, 1.6), (-1.8, 1.0), 2),
    "valley": (lambda x, y: (1 - x) ** 2 + 5 * (y - x ** 2) ** 2,
               lambda x, y: np.array([-2 * (1 - x) - 20 * x * (y - x ** 2), 10 * (y - x ** 2)]),
               lambda x, y: (2 - 20 * y + 60 * x ** 2, -20 * x, 10.0), (-1.7, 1.7, -0.9, 2.1), (-1.2, 1.0), 3),
    "cubic": (lambda x, y: x ** 3 - 3 * x + y ** 2, lambda x, y: np.array([3 * x ** 2 - 3, 2 * y]),
              lambda x, y: (6 * x, 0.0, 2.0), (-2.2, 2.2, -1.8, 1.8), (-1.4, 0.8), 1.4),
    "egg": (lambda x, y: np.cos(x) * np.cos(y), lambda x, y: np.array([-np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)]),
            lambda x, y: (-np.cos(x) * np.cos(y), np.sin(x) * np.sin(y), -np.cos(x) * np.cos(y)),
            (-3.6, 3.6, -3.6, 3.6), (0.5, 0.35), 1),
}
f, grad, hess, box, start, lp = SURF[FUN]
x0 = np.array(X0 if X0 is not None else start, float)


def hessian(p):
    a, b, c = hess(*p)
    return np.array([[a, b], [b, c]])


def newton_step(p):
    return -np.linalg.solve(hessian(p), grad(*p))                 # solve H d = -g instead of inverting H


def walk(step, n):
    pts = [x0]
    for _ in range(n):
        p = pts[-1] + step(pts[-1])
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 3 * max(map(abs, box)):   # ran off the plot: diverged
            break
        pts.append(p)
    return np.array(pts)


g0, H0 = grad(*x0), hessian(x0)
lam, Q = np.linalg.eigh(H0)                                        # curvatures and principal directions
quad = lambda X, Y: f(*x0) + g0[0] * (X - x0[0]) + g0[1] * (Y - x0[1]) + 0.5 * (
    H0[0, 0] * (X - x0[0]) ** 2 + 2 * H0[0, 1] * (X - x0[0]) * (Y - x0[1]) + H0[1, 1] * (Y - x0[1]) ** 2)
gd_path = walk(lambda p: -ETA * grad(*p), GD_STEPS)
nt_path = walk(newton_step, NEWTON_STEPS)

xs, ys = np.linspace(box[0], box[1], 200), np.linspace(box[2], box[3], 200)
X, Y = np.meshgrid(xs, ys)
Z = f(X, Y)
levels = Z.min() + (Z.max() - Z.min()) * ((np.arange(16) + 0.5) / 16) ** lp

fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1, 1]})
ax[0].contour(X, Y, Z, levels, colors="0.6", linewidths=0.8)
ax[0].contour(X, Y, quad(X, Y), levels, colors="C1", linewidths=1.1)
span = box[1] - box[0]
for k in range(2):
    v = Q[:, k] * span * 0.16
    ax[0].plot([x0[0] - v[0], x0[0] + v[0]], [x0[1] - v[1], x0[1] + v[1]], color="C4", lw=2, ls="-" if lam[k] > 0 else "--")
gs = g0 * min(1, span * 0.22 / max(np.linalg.norm(g0), 1e-12))
ax[0].annotate("", x0 - gs, x0, arrowprops=dict(arrowstyle="->", color="C0", lw=2.5))   # downhill, -grad f
ax[0].plot(*gd_path.T, color="C2", lw=1.5, label=f"gradient steps (eta = {ETA:g})")
ax[0].plot(*nt_path.T, "o-", color="C3", ms=4, label="Newton steps")
ax[0].plot(*x0, "ko")
ax[0].set(xlim=box[:2], ylim=box[2:], aspect="equal", xlabel="x", ylabel="y",
          title="f (grey), quadratic model (orange), eigen-directions (pink)")
ax[0].legend(fontsize=8, loc="lower right")

u = -g0 / max(np.linalg.norm(g0), 1e-12)                          # slice along the downhill direction
t = np.linspace(-0.4 * 0.35 * span, 0.35 * span, 200)
pts = x0[:, None] + u[:, None] * t
ax[1].plot(t, f(*pts), color="k", lw=2, label="f along -grad f")
ax[1].plot(t, f(*x0) + (g0 @ u) * t, "--", color="C0", label="1st-order model")
ax[1].plot(t, f(*x0) + (g0 @ u) * t + 0.5 * (u @ H0 @ u) * t ** 2, ":", color="C1", lw=2, label="2nd-order model")
lo, hi = f(*pts).min(), f(*pts).max()
ax[1].set(ylim=(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo)), xlabel="distance t downhill", ylabel="f",
          title="slice along -grad f")
ax[1].legend(fontsize=8)

ax[2].semilogy([max(f(*p) - Z.min(), 1e-12) for p in gd_path], color="C2", label="gradient descent")
ax[2].semilogy([max(f(*p) - Z.min(), 1e-12) for p in nt_path], "o-", color="C3", ms=4, label="Newton")
ax[2].set(xlabel="step", ylabel="f - (lowest f on the grid)", title="progress"); ax[2].legend(fontsize=8)

shape = "bowl" if lam.min() > 0 else "cap" if lam.max() < 0 else "saddle"
print(f"{FUN} at ({x0[0]:g}, {x0[1]:g}): f = {f(*x0):.3f}, gradient = ({g0[0]:.2f}, {g0[1]:.2f})")
print(f"Hessian = [[{H0[0, 0]:.2f}, {H0[0, 1]:.2f}], [{H0[0, 1]:.2f}, {H0[1, 1]:.2f}]], "
      f"curvatures {lam[1]:.2f} and {lam[0]:.2f}: {shape}")
d = -ETA * g0
print(f"one gradient step: f = {f(*(x0 + d)):.3f} (tangent plane predicted {f(*x0) + g0 @ d:.3f})")
d = newton_step(x0)
print(f"one Newton step: f = {f(*(x0 + d)):.3f} (quadratic predicted {f(*x0) + g0 @ d + 0.5 * d @ H0 @ d:.3f})")
print(f"after {len(nt_path) - 1} Newton steps: ({nt_path[-1][0]:.3f}, {nt_path[-1][1]:.3f}), f = {f(*nt_path[-1]):.4f}")
print(f"after {len(gd_path) - 1} gradient steps: ({gd_path[-1][0]:.3f}, {gd_path[-1][1]:.3f}), f = {f(*gd_path[-1]):.4f}")
plt.show()
