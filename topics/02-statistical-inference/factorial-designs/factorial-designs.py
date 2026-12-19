"""Factorial and fractional factorial designs.

Bakes cakes according to four experimental plans and estimates the effect of four
factors (A, B, C, D). Shows why changing one factor at a time can miss the best recipe.
"""
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DESIGN = "full"   # full, half (D = ABC), poor half (D = AB), one at a time
NOISE = 2.0       # standard deviation of one run
EFFECT_A = 4.0    # true main effect of A (temperature)
EFFECT_B = 2.0    # true main effect of B (time)
EFFECT_AB = 6.0   # true interaction: how much B changes the effect of A
SEED = 1
REPEATS = 400

EFFECTS = {"A": EFFECT_A, "B": EFFECT_B, "C": 3.0, "D": 0.0, "AB": EFFECT_AB}
CORNERS = np.array(list(product([-1, 1], repeat=4)))             # all 16 settings of A, B, C, D


def column(runs, word):
    """Sign column of an effect: the product of its factors' columns, e.g. AB = A * B."""
    return np.prod([runs[:, "ABCD".index(letter)] for letter in word], axis=0)


a, b, c, d = CORNERS.T
low = -np.ones((1, 4), int)
one_changed = low + 2 * np.eye(4, dtype=int)
PLANS = {
    "full": CORNERS,
    "half": CORNERS[d == a * b * c],
    "poor half": CORNERS[d == a * b],
    "one at a time": np.vstack([np.repeat(low, 4, 0), np.repeat(one_changed, 3, 0)]),   # 16 runs
}
runs = PLANS[DESIGN]


def true_quality(x):
    return 60 + sum(size * column(x, word) for word, size in EFFECTS.items()) / 2


def alias_groups(x):
    """Effects with identical sign columns cannot be told apart: group them together."""
    groups = {}
    for word in ["".join(w) for k in (1, 2) for w in combinations("ABCD", k)]:
        groups.setdefault(tuple(column(x, word)), []).append(word)
    return list(groups.values())


def estimate(y):
    """Returns the names of the effects, their estimates and one standard error."""
    if DESIGN == "one at a time":
        base, changed = y[:4].mean(), y[4:].reshape(4, 3).mean(1)
        return [["A"], ["B"], ["C"], ["D"]], changed - base, NOISE * np.sqrt(1 / 4 + 1 / 3)
    names = alias_groups(runs)
    signs = np.array([column(runs, group[0]) for group in names])
    return names, 2 * signs @ y / len(y), 2 * NOISE / np.sqrt(len(y))   # mean(+) - mean(-)


def recommend(names, values, se):
    """Best corner according to the fitted model; weak interactions are ignored as noise."""
    score = np.zeros(16)
    for group, value in zip(names, values):
        if len(group[0]) == 1 or abs(value) > 1.5 * se:
            score += value * column(CORNERS, group[0]) / 2
    return CORNERS[np.argmax(score)]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
y = true_quality(runs) + NOISE * rng.normal(size=len(runs))
names, values, se = estimate(y)
choice = recommend(names, values, se)

best = true_quality(CORNERS).max()
shortfall = []
for _ in range(REPEATS):
    repeat = true_quality(runs) + NOISE * rng.normal(size=len(runs))
    shortfall.append(best - true_quality(recommend(*estimate(repeat))[None])[0])
shortfall = np.array(shortfall)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cubes", "cubes", "lines"], ["effects"] * 3],
                             figsize=(9, 7.5), layout="constrained")


def place(x):
    """Position of a corner in the drawing: D picks the cube, B moves diagonally "into" the page."""
    depth = 0.25 * (x[1] + 1)
    return np.array([2.6 * (x[3] > 0) + 0.5 * (x[0] + 1) + depth, 0.5 * (x[2] + 1) + depth])


cubes = ax["cubes"]
for p, q in combinations(CORNERS, 2):
    if (p != q).sum() == 1 and p[3] == q[3]:                     # edges of the two cubes
        cubes.plot(*np.array([place(p), place(q)]).T, color="0.75", lw=1, zorder=1)
quality = true_quality(CORNERS)
for corner in CORNERS:
    here = (runs == corner).all(1)
    if here.any():
        cubes.scatter(*place(corner), s=620, c=y[here].mean(), zorder=2,
                      vmin=quality.min() - 8, vmax=quality.max() + 4)
        cubes.text(*place(corner), f"{y[here].mean():.0f}", ha="center", va="center", fontsize=9, zorder=3,
                   color="white" if y[here].mean() > quality.mean() + 2 else "black")
    else:
        cubes.scatter(*place(corner), s=14, c="0.5", zorder=2)
cubes.scatter(*place(choice), s=950, facecolor="none", edgecolor="C1", lw=2, zorder=3)
cubes.set(title="cake quality (left cube: D low, right: D high; ring: recommended)", xticks=[], yticks=[],
          xlabel="A →  (B goes back, C goes up)", xlim=(-0.4, 4.5), ylim=(-0.35, 1.85))
cubes.grid(False)

for level, color in [(-1, "C0"), (1, "C1")]:                     # does the effect of A depend on B?
    cells = [(runs[:, 0] == s) & (runs[:, 1] == level) for s in (-1, 1)]
    points = [(s, y[cell].mean()) for s, cell in zip((-1, 1), cells) if cell.any()]
    ax["lines"].plot(*zip(*points), "o-", color=color, lw=2, label=f"B {'high' if level > 0 else 'low'}")
ax["lines"].set(title="interaction of A and B", xlim=(-1.4, 1.4), ylabel="mean quality")
ax["lines"].set_xticks([-1, 1], ["A low", "A high"])
ax["lines"].legend()

where = np.arange(len(names))
ax["effects"].bar(where, values, 0.55, yerr=1.96 * se, color="C0", alpha=0.65, label="estimate ± 1.96 SE")
ax["effects"].plot(where, [EFFECTS.get(g[0], 0) for g in names], "_", color="C2", ms=38, mew=3,
                   label="true value of the first-named effect")
ax["effects"].set_xticks(where, [" + ".join(g) for g in names])
ax["effects"].axhline(0, color="0.4", lw=1)
ax["effects"].set(title="estimated effects", ylabel="change in quality")
ax["effects"].legend(loc="upper right", markerscale=0.5)

arrows = lambda x: " ".join(f"{letter}{'+' if v > 0 else '-'}" for letter, v in zip("ABC", x))
print(f"design                   {DESIGN}, {len(runs)} runs")
print(f"standard error           {se:.2f}")
print("estimates                " + ", ".join(f"{'+'.join(g)} {v:.1f}" for g, v in zip(names, values)))
print(f"recommended / best       {arrows(choice)}  /  {arrows(CORNERS[np.argmax(quality)])}")
print(f"finds the best setting   {(shortfall < 1e-9).mean():.0%} of {REPEATS} repeats")
print(f"average shortfall        {shortfall.mean():.1f} points")
plt.show()
