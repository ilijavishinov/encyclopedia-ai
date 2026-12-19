"""Root finding: bisection, Newton & secant.

Runs the three classic methods on one function, draws their first steps and
compares how fast the error shrinks.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "x³ − 2x − 5"  # any key of FUNCTIONS
START = None              # x0; None takes the function's default start
STEPS = 3                 # iterations drawn in the top row
MAX_ITER = 60

FUNCTIONS = {  # name: f, derivative f', roots, bracket [a, b], default start, x range
    "x³ − 2x − 5": (lambda x: x**3 - 2 * x - 5, lambda x: 3 * x**2 - 2,
                    [2.0945514815423265], (1, 3), 2.0, (-1, 3.5)),
    "cos x − x": (lambda x: np.cos(x) - x, lambda x: -np.sin(x) - 1,
                  [0.7390851332151607], (0, 2), 2.5, (-1.5, 3)),
    "x³ − 2x + 2": (lambda x: x**3 - 2 * x + 2, lambda x: 3 * x**2 - 2,        # Newton can cycle
                    [-1.7692923542386314], (-3, 0), 0.0, (-2.5, 2)),
    "arctan x": (np.arctan, lambda x: 1 / (1 + x**2),                          # Newton can diverge
                 [0.0], (-2, 3), 1.2, (-4, 4)),
    "(x − 1)²(x + 2)": (lambda x: (x - 1)**2 * (x + 2),                        # double root at 1
                        lambda x: 2 * (x - 1) * (x + 2) + (x - 1)**2,
                        [1.0, -2.0], (0, 2), 2.0, (-2.8, 2.5)),
}
f, df, ROOTS, BRACKET, default_start, X_RANGE = FUNCTIONS[FUNCTION]
x0 = float(default_start if START is None else START)


def newton(x):
    """Follow the tangent at x down to zero."""
    path = [x]
    while len(path) <= MAX_ITER and abs(x) < 1e8 and (f(x) == 0 or df(x) != 0):
        x = x if f(x) == 0 else x - f(x) / df(x)
        path.append(x)
    return np.array(path)


def secant(a, b):
    """Follow the line through the last two points: Newton with an estimated slope."""
    path = [a, b]
    while len(path) <= MAX_ITER + 1 and abs(b) < 1e8:
        a, b = b, b if f(b) == f(a) else b - f(b) * (b - a) / (f(b) - f(a))
        path.append(b)
    return np.array(path)


def bisection(a, b):
    """Keep the half of [a, b] in which the sign changes. Needs a sign change to start."""
    if f(a) * f(b) > 0:
        return np.empty((0, 3))
    brackets = []
    for _ in range(MAX_ITER + 1):
        middle = (a + b) / 2
        brackets.append((a, b, middle))
        a, b = (a, middle) if f(a) * f(middle) <= 0 else (middle, b)
    return np.array(brackets)


def error(path):
    return np.min([abs(path - r) for r in ROOTS], axis=0)


def observed_order(e):
    """e[k+1] = C * e[k]^p  =>  p from the last three errors that are small but above rounding level."""
    p = np.nan
    for a, b, c in zip(e, e[1:], e[2:]):
        if a < 0.5 and 1e-14 < c < b < a:
            p = np.log(c / b) / np.log(b / a)
    return p


# --- compute ------------------------------------------------------------
tangents, chords, brackets = newton(x0), secant(x0 + 0.5, x0), bisection(*BRACKET)
errors = {"Newton": error(tangents), "secant": error(chords[1:]), "bisection": error(brackets[:, 2])}
COLORS = {"Newton": "C0", "secant": "C1", "bisection": "C2"}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["Newton", "secant", "bisection"], ["error"] * 3], figsize=(10, 7.5),
                             layout="constrained")
for name, used in [("Newton", tangents[:STEPS + 1]), ("secant", chords[:STEPS + 2]), ("bisection", BRACKET)]:
    left, right = np.clip([min(*used, ROOTS[0]), max(*used, ROOTS[0])], *X_RANGE)       # zoom to the steps
    xs = np.linspace(left - 0.2 * (right - left) - 0.01, right + 0.2 * (right - left) + 0.01, 400)
    margin = 0.25 * np.ptp(f(xs))
    ax[name].axhline(0, color="0.6", lw=1)
    ax[name].plot(xs, f(xs), "k", lw=1.8)
    ax[name].plot(ROOTS, np.zeros(len(ROOTS)), "o", color="0.4", label="true root", zorder=4)
    ax[name].set(title=f"{name}: {STEPS} iterations", xlabel="x", xlim=(xs[0], xs[-1]),
                 ylim=(f(xs).min() - margin, f(xs).max() + margin))
for i, (x, new) in enumerate(list(zip(tangents, tangents[1:]))[:STEPS]):
    ax["Newton"].plot([x, x], [0, f(x)], ":", color="0.5", lw=1)
    ax["Newton"].plot([x, new], [f(x), 0], "o-", color="C0", ms=4, label="tangent steps" if i == 0 else None)
for i, (a, b, new) in enumerate(list(zip(chords, chords[1:], chords[2:]))[:STEPS]):
    ax["secant"].plot([a, b], [f(a), f(b)], "o-", color="C1", ms=4, label="chord steps" if i == 0 else None)
    ax["secant"].plot([b, new], [f(b), 0], "--", color="C1", lw=1.2)
bottom, top = ax["bisection"].get_ylim()
for i, (a, b, middle) in enumerate(brackets[:STEPS + 1]):
    level = top - (i + 1) * (top - bottom) / 20
    ax["bisection"].plot([a, b], [level, level], color="C2", lw=3, label="brackets" if i == 0 else None)
    ax["bisection"].plot(middle, level, "k.", ms=6)
if len(brackets) == 0:
    ax["bisection"].text(0.5, 0.8, f"no sign change on {list(BRACKET)}:\nbisection cannot start", ha="center",
                         color="C7", transform=ax["bisection"].transAxes)
for name, e in errors.items():
    ax[name].legend(loc="lower right")
    ax["error"].semilogy(np.clip(e, 1e-16, 10), "o-", ms=3, color=COLORS[name],
                         label=name if len(e) else f"{name} (no bracket)")
ax["error"].set(title=f"error for f(x) = {FUNCTION}, start {x0:g}", xlabel="iteration k", ylabel="|error|",
                xlim=(0, 40), ylim=(5e-17, 20))
ax["error"].legend(loc="upper right")

print(f"f(x) = {FUNCTION}, start {x0:g}, bisection bracket {list(BRACKET)}")
print("method       iterations to |error| < 1e-10   observed order   x after", STEPS, "iterations")
for name, path in [("Newton", tangents), ("secant", chords[1:]), ("bisection", brackets[:, 2])]:
    e = errors[name]
    needed = np.argmax(e < 1e-10) if (e < 1e-10).any() else "never"
    order = observed_order(e) if name != "bisection" else np.nan  # bisection's error jumps around
    order = "-" if np.isnan(order) else f"{order:.2f}"
    x = f"{path[STEPS]:.10g}" if len(path) > STEPS else "-"
    print(f"{name:<13}{needed:<32}{order:<17}{x}")
plt.show()
