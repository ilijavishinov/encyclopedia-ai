"""Newton & quasi-Newton methods: steps that know the curvature.

Minimises a 2-D function with gradient descent, Newton, BFGS and L-BFGS. All four
use the same line search and differ only in how they choose the direction.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "rosenbrock"  # rosenbrock, quadratic, logistic
MEMORY = 5               # pairs (s, y) that L-BFGS keeps, 1 to 10
START = None             # e.g. (-1.2, 1.0); None takes the function's default start
ITERATIONS = 200
SEED = 4                 # data of the logistic regression

c, s = np.cos(0.5), np.sin(0.5)
A = np.array([[c, -s], [s, c]]) @ np.diag([30, 1]) @ np.array([[c, s], [-s, c]])   # condition number 30
LABELS = np.where(np.arange(60) % 2, 1.0, -1.0)[:, None]
POINTS = LABELS * [0.8, 0.4] + np.random.default_rng(SEED).normal(0, 0.9, (60, 2))
SIGNED = LABELS * POINTS                     # a point is classified correctly if SIGNED @ w > 0


def rosenbrock(x):                           # x has shape (2,) or (2, rows, columns)
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2


def rosenbrock_grad(x):
    return np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2), 200 * (x[1] - x[0]**2)])


def logistic(w):
    return np.logaddexp(0, -np.tensordot(SIGNED, w, 1)).mean(0) + 0.01 * (w**2).sum(0)


def logistic_grad(w):
    return -SIGNED.T @ (1 / (1 + np.exp(SIGNED @ w))) / len(SIGNED) + 0.02 * w


FUNCTIONS = {  # name: f, gradient, start, near the minimum, x1 range, x2 range, log10 levels
    "rosenbrock": (rosenbrock, rosenbrock_grad, (-1.2, 1), (1, 1), (-2, 2), (-1, 3), (-1, 3.5)),
    "quadratic": (lambda x: 0.5 * (x * np.tensordot(A, x, 1)).sum(0), lambda x: A @ x,
                  (-2.6, 1.6), (0, 0), (-3, 3), (-2, 2), (-2, 2)),
    "logistic": (logistic, logistic_grad, (-3.5, 5), (0, 0), (-4, 6), (-4, 6), (-3, 0.6)),
}
f, grad, default_start, near_minimum, X_RANGE, Y_RANGE, LEVELS = FUNCTIONS[FUNCTION]


def hessian(x, h=1e-5):
    """Second derivatives from central differences of the gradient."""
    H = np.array([(grad(x + e) - grad(x - e)) / (2 * h) for e in h * np.eye(len(x))])
    return (H + H.T) / 2


def newton_direction(x, g):
    H = hessian(x)
    lowest = np.linalg.eigvalsh(H)[0]
    if lowest < 1e-4:                        # not a bowl here: lift all curvatures until it is one
        H = H + (1e-3 - lowest) * np.eye(len(x))
    return -np.linalg.solve(H, g)


def bfgs_update(H, s, y):
    """Smallest change of H after which H y = s, as the last step showed."""
    rho = 1 / (y @ s)
    V = np.eye(len(s)) - rho * np.outer(s, y)
    return V @ H @ V.T + rho * np.outer(s, s)


def lbfgs_direction(pairs, g):
    """Two-loop recursion: the product -H g from the stored pairs, without ever building H."""
    q, alphas = g.copy(), []
    for s, y in reversed(pairs):
        alphas.append((s @ q) / (y @ s))
        q = q - alphas[-1] * y
    if pairs:
        s, y = pairs[-1]
        q = q * (s @ y) / (y @ y)            # first guess of the overall curvature
    for (s, y), alpha in zip(pairs, reversed(alphas)):
        q = q + s * (alpha - (y @ q) / (y @ s))
    return -q


def line_search(x, d, g):
    """Weak Wolfe conditions: shrink t if f drops too little, grow it while the slope is still steep."""
    t, low, high, best = 1.0, 0.0, np.inf, x
    for _ in range(60):
        new = x + t * d
        if f(new) > f(x) + 1e-4 * t * (g @ d):
            high = t
        elif grad(new) @ d < 0.9 * (g @ d):
            low, best = t, new
        else:
            return new
        t = (low + high) / 2 if high < np.inf else 2 * low
    return best


def minimise(method, x):
    H, pairs = np.eye(len(x)), []
    path, estimates = [x], [H]
    for _ in range(ITERATIONS):
        g = grad(x)
        if np.linalg.norm(g) > 1e-13:
            d = {"gradient descent": lambda: -g, "Newton": lambda: newton_direction(x, g),
                 "BFGS": lambda: -H @ g, "L-BFGS": lambda: lbfgs_direction(pairs, g)}[method]()
            if g @ d >= 0:                   # not a descent direction: fall back to the gradient
                d = -g
            new = line_search(x, d, g)
            s, y = new - x, grad(new) - g
            if s @ y > 1e-16:
                if len(pairs) == 0:
                    H = np.eye(len(x)) * (s @ y) / (y @ y)
                H = bfgs_update(H, s, y)
                pairs = (pairs + [(s, y)])[-MEMORY:]
            x = new
        path.append(x)
        estimates.append(H)
    return np.array(path), estimates


# --- compute ------------------------------------------------------------
x_min = np.array(near_minimum, dtype=float)
for _ in range(40):
    x_min = x_min - np.linalg.solve(hessian(x_min), grad(x_min))
start = np.array(default_start if START is None else START, dtype=float)
COLORS = {"gradient descent": "C6", "Newton": "C0", "BFGS": "C1", "L-BFGS": "C2"}
runs = {name: minimise(name, start) for name in COLORS}
gaps = {name: np.maximum(f(path.T) - f(x_min), 0) for name, (path, _) in runs.items()}

mismatch = []                                # how far BFGS's matrix is from the true inverse Hessian
for x, H in zip(*runs["BFGS"]):
    true_H = hessian(x)
    inverse = np.linalg.inv(true_H) if np.linalg.eigvalsh(true_H)[0] > 0 else np.full((2, 2), np.nan)
    mismatch.append(np.linalg.norm(H - inverse) / np.linalg.norm(inverse))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["gap", "H"]], figsize=(9, 9), height_ratios=[1.6, 1],
                             layout="constrained")
grid = np.array(np.meshgrid(np.linspace(*X_RANGE, 200), np.linspace(*Y_RANGE, 200)))
height = np.log10(f(grid) - f(x_min) + 1e-6)
ax["map"].contourf(*grid, height, levels=np.linspace(*LEVELS, 10), cmap="Blues_r", alpha=0.45, extend="both")
for name, (path, _) in runs.items():
    ax["map"].plot(*path.T, ".-", color=COLORS[name],
                   label=name + (f" (m = {MEMORY})" if name == "L-BFGS" else ""))
    ax["gap"].semilogy(np.maximum(gaps[name], 1e-12), color=COLORS[name], lw=2,
                       ls="--" if name == "L-BFGS" else "-")
ax["map"].plot(*x_min, "kx", ms=9, mew=2, label="minimum")
ax["map"].set(title=f"{FUNCTION}: paths from ({start[0]:g}, {start[1]:g})", xlabel="$x_1$", ylabel="$x_2$",
              xlim=X_RANGE, ylim=Y_RANGE)
ax["map"].grid(False)
ax["map"].legend(loc="upper right", frameon=True, framealpha=0.85, edgecolor="none")
ax["gap"].axhline(1e-8, color="0.6", ls="--", lw=1)
ax["gap"].set(title="distance from the minimum value", xlabel="iteration", ylabel="$f(x_k) - f^*$",
              ylim=(5e-13, None))
ax["H"].semilogy(np.maximum(mismatch[:61], 1e-12), color="C1", lw=2)
ax["H"].set(title="BFGS matrix vs true inverse Hessian", xlabel="iteration", ylabel="relative difference")

print(f"{FUNCTION}, start ({start[0]:g}, {start[1]:g}), minimum at ({x_min[0]:.4f}, {x_min[1]:.4f})")
for name, gap in gaps.items():
    needed = np.argmax(gap < 1e-8) if (gap < 1e-8).any() else f"> {ITERATIONS}"
    print(f"{name:<17} iterations to a gap below 1e-8: {needed!s:<6} final gap {gap[-1]:.1e}")
print(f"BFGS matrix vs true inverse Hessian at the end: {mismatch[-1]:.1%} off")
plt.show()
