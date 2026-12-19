"""Interpolation: Runge's phenomenon, Chebyshev nodes and cubic splines.

Passes a polynomial through equally spaced points, another one through Chebyshev
points, and a cubic spline, then compares their worst errors.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import binom

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "runge"  # runge, abs, sin
NODES = 11          # number of nodes N (3 to 41); the polynomial has degree N - 1
NOISE = 0.0         # noise added to the data values: 0, 1e-6 or 1e-3
SEED = 5            # only matters with noise

FUNCTIONS = {       # name: (formula, function, y-limits of the plot)
    "runge": ("$1/(1+25x^2)$", lambda x: 1 / (1 + 25 * x**2), (-0.6, 1.7)),
    "abs": ("$|x|$", abs, (-0.5, 1.7)),
    "sin": (r"$\sin(\pi x)$", lambda x: np.sin(np.pi * x), (-1.6, 2.1)),
}


def barycentric(nodes, values, weights, x):
    """Evaluate the one polynomial through all points in the numerically stable form."""
    gap = x[:, None] - nodes
    exact_hit = gap == 0
    gap[exact_hit] = 1                                # avoid 0/0: those points are filled in below
    pull = weights / gap
    p = (pull @ values) / pull.sum(1)
    row, column = np.nonzero(exact_hit)
    p[row] = values[column]
    return p


def cubic_spline(nodes, values, x):
    """Natural cubic spline (equal spacing h). M = its second derivative at the nodes."""
    n, h = len(nodes), nodes[1] - nodes[0]
    M = np.zeros(n)                                   # natural: no curvature at both ends
    # equal slopes from the left and from the right at every inner node: a tridiagonal system
    system = (np.diag(np.full(n - 2, 4.0)) + np.diag(np.ones(n - 3), 1) + np.diag(np.ones(n - 3), -1)) * h / 6
    M[1:-1] = np.linalg.solve(system, np.diff(values, 2) / h)
    i = np.clip(((x - nodes[0]) / h).astype(int), 0, n - 2)      # which interval is x in?
    a, b = (nodes[i + 1] - x) / h, (x - nodes[i]) / h            # distance to its right and left end
    return a * values[i] + b * values[i + 1] + ((a**3 - a) * M[i] + (b**3 - b) * M[i + 1]) * h**2 / 6


def interpolate(method, f, n, x):
    """Returns the nodes, the (noisy) data and the interpolant at x."""
    j = np.arange(n)
    sign = (-1.0)**j
    nodes = -np.cos(j * np.pi / (n - 1)) if method == "Chebyshev" else -1 + 2 * j / (n - 1)
    values = f(nodes) + NOISE * np.random.default_rng(SEED + n).normal(size=n)
    if method == "spline":
        return nodes, values, cubic_spline(nodes, values, x)
    if method == "Chebyshev":                         # weights +-1, halved at the two ends
        weights = sign * np.where((j == 0) | (j == n - 1), 0.5, 1)
    else:                                             # +-"n choose j": huge in the middle, tiny at the ends
        weights = sign * binom(n - 1, j)
    return nodes, values, barycentric(nodes, values, weights, x)


# --- compute ------------------------------------------------------------
formula, f, limits = FUNCTIONS[FUNCTION]
x = np.linspace(-1, 1, 801)
METHODS = {"equispaced": ("equispaced polynomial", "C7"), "Chebyshev": ("Chebyshev-node polynomial", "C0"),
           "spline": ("cubic spline (equispaced knots)", "C2")}
fits = {m: interpolate(m, f, NODES, x) for m in METHODS}
sizes = np.arange(3, 42, 2)
errors = {m: [abs(interpolate(m, f, n, x)[2] - f(x)).max() for n in sizes] for m in METHODS}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[1.3, 1], layout="constrained")
top.plot(x, f(x), color="k", lw=5, alpha=0.25, label="true f(x) = " + formula)
for m in reversed(METHODS):
    nodes, values, p = fits[m]
    top.plot(x, p, color=METHODS[m][1], label=METHODS[m][0])
    if m != "spline":                                 # the spline uses the red points
        top.plot(nodes, values, "o", color=METHODS[m][1], ms=5)
top.set(title=f"{NODES} nodes", xlabel="x", ylim=limits, xlim=(-1.02, 1.02))
top.legend(loc="upper center", ncols=2)

for m, e in errors.items():
    bottom.semilogy(sizes, e, ".-", color=METHODS[m][1])
bottom.axvline(NODES, color="k", ls=":", lw=1.2)
bottom.set(title="largest error on [−1, 1] (same colours; dotted line = current N)",
           xlabel="number of nodes N", ylabel="max |p(x) − f(x)|",
           ylim=(1e-16 if FUNCTION == "sin" else 1e-5, 1e4))

shown = sorted({NODES, 21, 41})
print(f"{FUNCTION}, noise {NOISE:g}: largest error on [-1, 1]")
print(f"{'nodes':<32}" + "".join(f"{n:>10}" for n in shown))
for m, (name, _) in METHODS.items():
    print(f"{name:<32}" + "".join(f"{abs(interpolate(m, f, n, x)[2] - f(x)).max():>10.2g}" for n in shown))
plt.show()
