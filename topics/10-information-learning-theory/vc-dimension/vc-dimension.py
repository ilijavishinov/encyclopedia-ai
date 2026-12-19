"""VC dimension: how many points can a class shatter?

Tries every labeling of a few points, finds a rule that produces it (or proves
there is none), and counts how many labelings each class of rules can make.
"""
import itertools
from math import comb

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

# --- knobs (same as on the page) ---------------------------------------
RULES = "half-planes"  # half-planes, discs, rectangles, convex polygons
POINTS = 4             # number of points m (6 points and "discs" take a few seconds)
TRIES = 8              # random placements tried per m
SEED = 4

VC = {"half-planes": 3, "discs": 3, "rectangles": 4, "convex polygons": np.inf}[RULES]
rng = np.random.default_rng(SEED)


def features(X):
    """Half-planes are linear in (1, x, y); discs are linear in (1, x, y, x² + y²)."""
    cols = [np.ones(len(X)), X[:, 0], X[:, 1]]
    return np.stack(cols + [(X**2).sum(1)] * (RULES == "discs"), axis=1)


def linear_rule(X, y):
    """Weights w with y·(features·w) >= t for the largest margin t, or None if impossible."""
    F = features(X)
    d = F.shape[1]
    limits = [(-1, 1)] * d
    if RULES == "discs":
        limits[-1] = (-1, -1e-3)               # minus x² + y²: "yes" must be inside the circle
    sol = linprog(np.r_[np.zeros(d), -1], A_ub=np.c_[-y[:, None] * F, np.ones(len(X))],
                  b_ub=np.zeros(len(X)), bounds=limits + [(None, None)])
    w, t = sol.x[:d], sol.x[d]
    return (lambda G: features(G) @ w > 0) if t > 1e-7 else None


def rectangle_rule(X, y):
    """The tightest box around the + points works, or nothing does."""
    if not (y > 0).any():
        return lambda G: np.zeros(len(G), bool)
    low, high = X[y > 0].min(0), X[y > 0].max(0)
    rule = lambda G: ((G >= low - 1e-9) & (G <= high + 1e-9)).all(1)
    return rule if (rule(X) == (y > 0)).all() else None


def convex_rule(X, y):
    """A point is inside the hull of the + points unless some line separates it from them."""
    hull = X[y > 0]
    if len(hull) == 0:
        return lambda G: np.zeros(len(G), bool)
    angle = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    directions = np.stack([np.cos(angle), np.sin(angle)])
    reach = (hull @ directions).max(0)
    rule = lambda G: (G @ directions <= reach + 1e-3).all(1)
    return rule if (rule(X) == (y > 0)).all() else None


find_rule = {"rectangles": rectangle_rule, "convex polygons": convex_rule}.get(RULES, linear_rule)


def labelings(m):
    return [np.array(s) for s in itertools.product([-1, 1], repeat=m)]


def count(X):
    return sum(find_rule(X, y) is not None for y in labelings(len(X)))


def best_placement(m):
    """The placement with the most possible labelings among a few random ones."""
    tries = [rng.uniform(0.08, 0.92, (m, 2)) for _ in range(TRIES)]
    scores = [count(X) for X in tries]
    return tries[int(np.argmax(scores))], max(scores)


# --- compute ------------------------------------------------------------
X, possible = best_placement(POINTS)
found = {m: best_placement(m)[1] for m in range(1, min(POINTS, 5) + 1)} | {POINTS: possible}
m_axis = np.arange(1, 16)
sauer = [sum(comb(m, i) for i in range(int(min(m, VC)) + 1)) for m in m_axis]

# --- draw ---------------------------------------------------------------
cols = {1: 2, 2: 4, 3: 4, 4: 8, 5: 8, 6: 16}[POINTS]
rows = 2**POINTS // cols
fig = plt.figure(figsize=(9, 2.8 + 8.6 * rows / cols), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[8.6 * rows / cols, 2.8])
g = np.linspace(0, 1, 60)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
for ax, y in zip(top.subplots(rows, cols).flat, labelings(POINTS)):
    rule = find_rule(X, y)
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.grid(False)
    if rule is None:
        ax.set_facecolor("0.9")
        ax.plot([0, 1], [1, 0], "C7", lw=2)
    else:
        ax.contourf(g, g, rule(grid).reshape(60, 60), levels=[-0.5, 0.5, 1.5], colors=["#fdeadf", "#bcd7f6"])
    ax.scatter(*X.T, s=26, c=np.where(y > 0, "C0", "C1"), zorder=3)
top.suptitle(f"{RULES}: {possible} of {2**POINTS} labelings are possible (blue = +)")

ax = bottom.subplots()
ax.plot(m_axis, m_axis, "--", color="0.4", label="all $2^m$ labelings")
ax.plot(m_axis, np.log2(sauer), "C0", lw=2, label="Sauer–Shelah limit")
ax.plot(list(found), np.log2(list(found.values())), "C1o", label="most found here")
if np.isfinite(VC):
    ax.axvspan(0.5, VC + 0.5, color="C2", alpha=0.12, label=f"can be shattered (m ≤ {VC})")
ax.set(xlabel="number of points m", ylabel="log₂ labelings", xlim=(0.5, 15), ylim=(0, 15))
ax.legend(loc="upper left")

print(f"rules            {RULES}, VC dimension {VC}")
print(f"{POINTS} points         {possible} of {2**POINTS} labelings" + ("  (shattered)" if possible == 2**POINTS else ""))
print("most found       " + ", ".join(f"m={m}: {c}" for m, c in sorted(found.items())))
print(f"limit, m = 15    {sauer[-1]:,} of {2**15:,}")
plt.show()
