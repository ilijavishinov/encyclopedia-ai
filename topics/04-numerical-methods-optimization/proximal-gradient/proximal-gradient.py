"""Proximal gradient: ISTA and FISTA.

Solves the lasso by alternating a gradient step on the smooth loss with a
shrink step for the L1 penalty, first in 2-D and then with 150 features.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PENALTY = 0.1                  # lambda / lambda_max (0.02 to 0.6); at 1 the solution is exactly 0
CENTER = np.array([1.6, 0.1])  # minimum of the smooth part in the 2-D example
ITERATIONS = 500
SAMPLES, FEATURES, TRUE_NONZEROS = 60, 150, 8
SEED = 26


def soft_threshold(v, t):
    """The prox of t*|x|: move every entry towards 0 by t, and stop at exactly 0."""
    return np.sign(v) * np.maximum(abs(v) - t, 0)


class Lasso:
    """Minimise F(x) = 0.5*x@H@x - h@x + constant + lam*|x|_1. The first three terms are the smooth part."""

    def __init__(self, H, h, constant):
        self.H, self.h, self.constant = H, h, constant
        self.lipschitz = np.linalg.eigvalsh(H)[-1]            # largest curvature: sets the safe step size 1/L
        self.lam = PENALTY * abs(h).max()                     # at lam = max|h| the solution is exactly 0

    def gradient(self, x):
        return self.H @ x - self.h

    def objective(self, x):
        return 0.5 * x @ self.H @ x - self.h @ x + self.constant + self.lam * abs(x).sum()

    def prox_step(self, x):
        """Gradient step on the smooth part, then shrink."""
        return soft_threshold(x - self.gradient(x) / self.lipschitz, self.lam / self.lipschitz)


def ista(problem, x, steps):
    path = [x]
    for _ in range(steps):
        path.append(problem.prox_step(path[-1]))
    return np.array(path)


def fista(problem, x, steps, restart=False):
    """ISTA applied at a point y that is extrapolated from the last two iterates."""
    path, y, t = [x], x, 1.0
    for _ in range(steps):
        new = problem.prox_step(y)
        if restart and problem.objective(new) > problem.objective(path[-1]):
            y, t = path[-1], 1.0                              # the momentum overshot: drop it and try again
            path.append(path[-1])
            continue
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        y = new + (t - 1) / t_new * (new - path[-1])
        path.append(new)
        t = t_new
    return np.array(path)


def subgradient(problem, x, steps):
    """The classical alternative: treat sign(x) as the slope of |x| and shrink the step size over time."""
    path = [x]
    for k in range(steps):
        slope = problem.gradient(path[-1]) + problem.lam * np.sign(path[-1])
        path.append(path[-1] - slope / (problem.lipschitz * np.sqrt(k + 1)))
    return np.array(path)


# --- 2-D example --------------------------------------------------------
c, s = np.cos(0.4), np.sin(0.4)
H2 = np.array([[c, -s], [s, c]]) @ np.diag([1.0, 5.0]) @ np.array([[c, s], [-s, c]])
small = Lasso(H2, H2 @ CENTER, 0.5 * CENTER @ H2 @ CENTER)    # = 0.5*(x - CENTER)@H2@(x - CENTER) + penalty
start = np.array([-1.6, 1.5])
path_ista, path_fista = ista(small, start, 60), fista(small, start, 60)
solution = ista(small, start, 3000)[-1] + 0.0

# --- lasso regression with more features than samples -------------------
rng = np.random.default_rng(SEED)
A = rng.normal(size=(SAMPLES, FEATURES)) / np.sqrt(SAMPLES)
truth = np.zeros(FEATURES)
used = rng.choice(FEATURES, TRUE_NONZEROS, replace=False)
truth[used] = rng.choice([-1, 1], TRUE_NONZEROS) * rng.uniform(1, 2, TRUE_NONZEROS)
y = A @ truth + rng.normal(0, 0.01, SAMPLES)
big = Lasso(A.T @ A, A.T @ y, 0.5 * y @ y)                    # = 0.5*|A x - y|^2 + penalty
zero = np.zeros(FEATURES)
reference = fista(big, zero, 1500, restart=True)[-1]
paths = {"subgradient (best so far)": (subgradient(big, zero, ITERATIONS), "C3"),
         "ISTA": (ista(big, zero, ITERATIONS), "C1"),
         "FISTA": (fista(big, zero, ITERATIONS), "C0"),
         "FISTA + restart": (fista(big, zero, ITERATIONS, restart=True), "C2")}
values = {name: np.array([big.objective(x) for x in path]) for name, (path, _) in paths.items()}
values["subgradient (best so far)"] = np.minimum.accumulate(values["subgradient (best so far)"])
F_star = min(big.objective(reference), *(v.min() for v in values.values()))
gaps = {name: (v - F_star) / F_star for name, v in values.items()}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9.5), height_ratios=[1.3, 1], layout="constrained")
g1, g2 = np.meshgrid(np.linspace(-2, 2.4, 250), np.linspace(-0.8, 2, 250))
F = np.array([small.objective(p) for p in np.c_[g1.ravel(), g2.ravel()]]).reshape(g1.shape)
top.contour(g1, g2, np.log(F - small.objective(solution) + 1e-6), np.linspace(-5, 2.5, 14), colors="0.85",
            linestyles="-", linewidths=1)
top.axhline(0, color="0.5", lw=1)
top.axvline(0, color="0.5", lw=1)
for k in range(12):
    after_gradient = path_ista[k] - small.gradient(path_ista[k]) / small.lipschitz
    names = ("ISTA: gradient step", "ISTA: shrink step") if k == 0 else (None, None)
    top.plot(*np.c_[path_ista[k], after_gradient], "--", color="C1", lw=1.2, label=names[0])
    top.plot(*np.c_[after_gradient, path_ista[k + 1]], color="C1", lw=2.5, label=names[1])
top.plot(*path_ista.T, "o", color="C1", ms=4)
top.plot(*path_fista.T, "o-", color="C0", ms=4, label="FISTA")
top.plot(*CENTER, "kx", ms=8, mew=2, label="minimum of the smooth part")
top.plot(*solution, "o", color="C7", ms=10, label="lasso solution")
top.set(title="two weights", xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xlim=(-2, 2.4), ylim=(-0.8, 2))
top.grid(False)
top.legend(loc="upper right")
for name, gap in gaps.items():
    bottom.semilogy(np.maximum(gap, 1e-10), color=paths[name][1], label=name)
bottom.set(title=f"lasso with {FEATURES} features and {SAMPLES} samples",
           xlabel="iteration (one gradient each)", ylabel="(F − F*) / F*", ylim=(5e-11, 100))
bottom.legend(loc="center right")

found = abs(reference) > 1e-8
print(f"2-D solution            ({solution[0]:.3f}, {solution[1]:.3f})")
print(f"ISTA: x2 is exactly 0   from iteration {np.argmax(path_ista[:, 1] == 0)} on" if solution[1] == 0 else
      "the 2-D solution is not on the x1 axis")
correct = (found & (truth != 0)).sum()
print(f"lasso nonzeros          {found.sum()} ({correct} of the {TRUE_NONZEROS} true ones)")
for name, gap in gaps.items():
    below = np.flatnonzero(gap < 1e-6)
    print(f"{name:<26} " + (f"relative gap 1e-6 after {below[0]} iterations" if len(below) else
                            f"gap {gap[-1]:.1e} after {ITERATIONS} iterations"))
plt.show()
