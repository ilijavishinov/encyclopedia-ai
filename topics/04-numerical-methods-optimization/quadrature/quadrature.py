"""Numerical integration: trapezoid, Simpson and Gauss quadrature.

Every rule is a weighted sum of function values. This script builds the nodes
and weights of three rules and measures how fast their errors shrink.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
INTEGRAND = "exp"  # exp, periodic, runge, sqrt, kink
RULE = "Simpson"   # rule drawn in the top plot: trapezoid, Simpson, Gauss
N = 5              # function evaluations in the top plot (2 to 24)

INTEGRANDS = {     # name: (formula, function, a, b, exact integral)
    "exp": ("$e^x$", np.exp, 0, 1, np.e - 1),
    "periodic": (r"$e^{\cos x}$", lambda x: np.exp(np.cos(x)), 0, 2 * np.pi, 7.954926521012845),
    "runge": ("$1/(1+25x^2)$", lambda x: 1 / (1 + 25 * x**2), -1, 1, 0.4 * np.arctan(5)),
    "sqrt": (r"$\sqrt{x}$", np.sqrt, 0, 1, 2 / 3),
    "kink": ("$|x-0.3|$", lambda x: abs(x - 0.3), -1, 1, 1.09),
}


def trapezoid(n, a, b):
    """Straight segments through n equally spaced points."""
    x = np.linspace(a, b, n)
    w = np.full(n, (b - a) / (n - 1))
    w[[0, -1]] /= 2
    return x, w


def simpson(n, a, b):
    """Parabolas through triples of points. Needs an odd number of points: an even n drops one."""
    n = max(3, n - 1 + n % 2)
    x = np.linspace(a, b, n)
    w = np.full(n, 2.0)
    w[1::2] = 4
    w[[0, -1]] = 1
    return x, w * (b - a) / (n - 1) / 3


def gauss_legendre(n, a, b):
    """Nodes = roots of the Legendre polynomial P_n, found with Newton's method."""
    z = np.cos(np.pi * (np.arange(1, n + 1) - 0.25) / (n + 0.5))   # very good starting guesses
    for _ in range(10):
        p, previous = z, np.ones(n)                                # P_1 and P_0
        for j in range(2, n + 1):                                  # three-term recurrence up to P_n
            p, previous = ((2 * j - 1) * z * p - (j - 1) * previous) / j, p
        derivative = n * (z * p - previous) / (z**2 - 1)
        z = z - p / derivative
    w = 2 / ((1 - z**2) * derivative**2)
    return (a + b) / 2 + (b - a) / 2 * z, (b - a) / 2 * w          # from [-1, 1] to [a, b]


RULES = {"trapezoid": (trapezoid, "C1"), "Simpson": (simpson, "C2"), "Gauss": (gauss_legendre, "C0")}

# --- compute ------------------------------------------------------------
formula, f, a, b, truth = INTEGRANDS[INTEGRAND]


def error(rule, n):
    x, w = RULES[rule][0](n, a, b)
    return abs(w @ f(x) - truth)


sizes = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 28, 33, 40, 48, 56, 65, 80, 96, 112, 129,
                  160, 192, 224, 257])
errors = {rule: np.array([error(rule, n) for n in sizes]) for rule in RULES}
x, w = RULES[RULE][0](N, a, b)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[1.1, 1], layout="constrained")
color = RULES[RULE][1]
fine = np.linspace(a, b, 1000)
if RULE == "trapezoid":
    top.fill_between(x, f(x), color=color, alpha=0.25, label="area that is summed")
    top.plot(x, f(x), color=color)
elif RULE == "Simpson":
    for i in range(0, len(x) - 2, 2):                              # one parabola per triple of points
        piece = np.linspace(x[i], x[i + 2], 60)
        y = np.polyval(np.polyfit(x[i:i + 3], f(x[i:i + 3]), 2), piece)
        top.fill_between(piece, y, color=color, alpha=0.25, lw=0,
                         label="area that is summed" if i == 0 else None)
        top.plot(piece, y, color=color)
        top.axvline(x[i + 2], color=color, lw=0.8, alpha=0.5)
else:
    top.bar(x, f(x), w, color=color, alpha=0.25, edgecolor=color, label="rectangles: width = weight")
top.plot(fine, f(fine), "k", label="f(x) = " + formula)
top.plot(x, f(x), "o", color=color, label=f"{len(x)} evaluations")
top.set(title=f"{RULE} rule: estimate {w @ f(x):.6f}, exact {truth:.6f}", xlabel="x",
        ylim=(0, 1.35 * f(fine).max()))
top.legend(loc="upper left", ncols=3)

for rule, e in errors.items():
    bottom.loglog(sizes, np.maximum(e, 1e-17), ".-", color=RULES[rule][1],
                  lw=2.6 if rule == RULE else 1.5, label=rule)
bottom.axvline(N, color="k", ls=":", lw=1.2, label="N of the top plot")
bottom.set(title="error of each rule", xlabel="function evaluations N", ylabel="|error|", ylim=(3e-17, 3),
           xticks=2**np.arange(1, 9), xticklabels=2**np.arange(1, 9))
bottom.minorticks_off()
bottom.legend(loc="lower left")

print(f"integral of {INTEGRAND} from {a:g} to {b:.4g} = {truth:.10f}")
print(f"{'error with N =':<16}" + "".join(f"{n:>10}" for n in (N, 17, 65, 257)))
for rule in RULES:
    print(f"{rule:<16}" + "".join(f"{error(rule, n):>10.1e}" for n in (N, 17, 65, 257)))
print(f"weights of the drawn rule: {np.round(w, 3)}")
plt.show()
