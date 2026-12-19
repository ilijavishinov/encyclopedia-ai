"""Nonlinear least squares: Gauss-Newton & Levenberg-Marquardt.

Fits a curve with two parameters by repeated linear regressions and compares the
bold method, the method with a brake, and plain steepest descent.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "decay"     # decay, saturation, wave
START = None        # starting guess (a, b); None = the page's default
DAMPING = 1e-2      # initial damping of Levenberg-Marquardt
NOISE = 0.2
STEPS = 40
N = 24
SEED = 1

MODELS = {          # formula, its derivatives by a and b, true (a, b), default start, map range, largest x
    "decay": (lambda x, a, b: a * np.exp(-b * x),
              lambda x, a, b: (np.exp(-b * x), -a * x * np.exp(-b * x)), (4, 0.8), (1, 3), (0, 8, -0.3, 4),
              6),
    "saturation": (lambda x, a, b: a * x / (b + x),
                   lambda x, a, b: (x / (b + x), -a * x / (b + x)**2), (5, 1.5), (2, 8), (0, 12, 0.05, 10),
                   8),
    "wave": (lambda x, a, b: a * np.sin(b * x),
             lambda x, a, b: (np.sin(b * x), a * x * np.cos(b * x)), (2, 1.7), (1, 2.6), (-1, 4, 0.2, 4), 8),
}
f, derivatives, truth, default_start, box, x_max = MODELS[MODEL]
start = np.array(START or default_start, float)

x = x_max * (np.arange(N) + 0.5) / N
y = f(x, *truth) + np.random.default_rng(SEED).normal(0, NOISE, N)


def sum_of_squares(theta):
    with np.errstate(over="ignore", invalid="ignore"):
        s = ((y - f(x, *theta))**2).sum()
    return s if np.isfinite(s) else np.inf


def linearize(theta):
    """J'J and J'r: all that a linear regression of the residuals on the Jacobian needs."""
    J = np.column_stack(derivatives(x, *theta))
    return J.T @ J, J.T @ (y - f(x, *theta))


def gauss_newton(theta):
    path = [theta]
    for _ in range(STEPS):
        with np.errstate(all="ignore"):
            A, g = linearize(path[-1])
        if not np.isfinite(A).all() or np.linalg.cond(A) > 1e15:
            break                                   # it has jumped out of the sensible region
        path.append(path[-1] + np.linalg.solve(A, g))
    return np.array(path)


def levenberg_marquardt(theta, steps=STEPS, damping=DAMPING):
    path = [theta]
    for _ in range(steps):
        A, g = linearize(path[-1])
        trial = path[-1] + np.linalg.solve(A + damping * np.diag(np.diag(A)), g)
        if sum_of_squares(trial) <= sum_of_squares(path[-1]):
            path.append(trial)                      # good jump: keep it and release the brake
            damping = max(damping / 10, 1e-12)
        else:
            path.append(path[-1])                   # bad jump: stay and brake harder
            damping *= 10
    return np.array(path)


def steepest_descent(theta):
    path, step = [theta], 0.1
    for _ in range(STEPS):
        _, downhill = linearize(path[-1])
        step, here = 2 * step, path[-1]
        # halve the step until the descent is at least half of what the slope promises
        while step > 1e-12 and sum_of_squares(here + step * downhill) > (
                sum_of_squares(here) - 0.5 * step * downhill @ downhill):
            step /= 2
        path.append(here + step * downhill)
    return np.array(path)


# --- compute ------------------------------------------------------------
paths = {"steepest descent": steepest_descent(start), "Gauss-Newton": gauss_newton(start),
         "Levenberg-Marquardt": levenberg_marquardt(start)}
colors = ["C3", "C1", "C6"]
best = levenberg_marquardt(np.array(truth, float), steps=200)[-1]     # reference: start at the truth
s_best = sum_of_squares(best)
standard_errors = np.sqrt(np.diag(np.linalg.inv(linearize(best)[0])) * s_best / (N - 2))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["data", "loss"]], figsize=(9, 8),
                             height_ratios=[1.4, 1], layout="constrained")
a, b = np.linspace(*box[:2], 150), np.linspace(*box[2:], 120)
surface = np.log10([[sum_of_squares((ai, bi)) + 0.02 for ai in a] for bi in b])
levels = np.linspace(surface.min(), np.quantile(surface, 0.9), 14)
ax["map"].contourf(a, b, surface, levels, extend="max")
for (name, path), color in zip(paths.items(), colors):
    ax["map"].plot(*path.T, "o-", color=color, ms=4, label=name)
    loss = np.array([sum_of_squares(p) for p in path])
    ax["loss"].semilogy(np.maximum(loss - s_best, 1e-8), color=color)
ax["map"].plot(*start, "o", ms=12, mfc="none", mec="k", label="start")
ax["map"].plot(*best, "x", color="C7", ms=10, mew=3, label="best fit")
ax["map"].set(title="sum of squares (darker = larger)", xlabel="a", ylabel="b", xlim=box[:2], ylim=box[2:])
ax["map"].legend(loc="upper right", facecolor="white", frameon=True)

g = np.linspace(0, x_max, 300)
ax["data"].plot(x, y, "o", color="C0", label="data")
ax["data"].plot(g, f(g, *start), "--", color="0.5", label="start")
ax["data"].plot(g, f(g, *paths["Levenberg-Marquardt"][-1]), color="C6", lw=2.5, label="Levenberg-Marquardt")
ax["data"].set(title=MODEL, xlabel="x", ylabel="y")
ax["data"].legend()
ax["loss"].set(title="excess sum of squares", xlabel="iteration", ylim=(5e-9, 1e4))

print(f"best fit             a = {best[0]:.2f} ± {standard_errors[0]:.2f}, "
      f"b = {best[1]:.2f} ± {standard_errors[1]:.2f}")
for name, path in paths.items():
    done = [i for i, p in enumerate(path) if sum_of_squares(p) - s_best < 1e-4 * (s_best + 1e-6)]
    result = f"arrives after {done[0]} steps" if done else f"has not arrived after {len(path) - 1} steps"
    print(f"{name:<20} {result}, last (a, b) = ({path[-1][0]:.3g}, {path[-1][1]:.3g})")
plt.show()
