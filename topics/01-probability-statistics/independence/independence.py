"""Independence & conditional independence: what happens inside a slice of Z?

Simulates X, Y and Z from a causal structure, then measures the correlation of X and
Y overall and inside slices of Z. Conditioning can remove a relationship or create one.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRUCTURE = "common cause"  # independent, common cause, chain, collider, naive Bayes
STRENGTH = 1.0              # s: strength of every arrow, 0 to 2
SLICE = 4                   # highlighted slice of Z, 1 (lowest) to 8 (highest)
N = 2000                    # number of points
SLICES = 8
SEED = 1

s = STRENGTH


def simulate(rng):
    """Every variable is s times its causes plus its own standard normal noise."""
    e1, e2, e3 = rng.normal(size=(3, N))
    if STRUCTURE == "common cause":              # X <- Z -> Y
        z = e3
        return s * z + e1, s * z + e2, z
    if STRUCTURE == "chain":                     # X -> Z -> Y
        x = e1
        z = s * x + e3
        return x, s * z + e2, z
    if STRUCTURE == "collider":                  # X -> Z <- Y
        return e1, e2, s * (e1 + e2) + e3
    if STRUCTURE == "naive Bayes":               # Z is a class, 0 or 1; it shifts X and Y
        z = rng.integers(0, 2, N)
        return s * (2 * z - 1) + e1, s * (2 * z - 1) + e2, z
    return e1, e2, e3


# exact values for an infinite sample: (corr(X, Y), partial correlation given the exact Z)
THEORY = {
    "independent": (0, 0),
    "common cause": (s**2 / (1 + s**2), 0),
    "chain": (s**2 / np.sqrt(s**2 * (s**2 + 1) + 1), 0),
    "collider": (0, -(s**2) / (1 + s**2)),
    "naive Bayes": (s**2 / (1 + s**2), 0),
}
ARROWS = {"independent": "X   Y   Z", "common cause": "X ← Z → Y", "chain": "X → Z → Y",
          "collider": "X → Z ← Y", "naive Bayes": "X ← class Z → Y"}


def corr(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    return (dx @ dy) / np.sqrt((dx @ dx) * (dy @ dy))


def partial_corr(x, y, z):
    """Correlation that is left after the linear effect of Z is removed from X and Y."""
    xy, xz, yz = corr(x, y), corr(x, z), corr(y, z)
    return (xy - xz * yz) / np.sqrt((1 - xz**2) * (1 - yz**2))


def cut_into_slices(z):
    """Slice number (1 to SLICES) of every point: equal shares of the points, from low to high Z."""
    number = np.empty(N, int)
    groups = [z == 0, z == 1] if STRUCTURE == "naive Bayes" else [np.full(N, True)]   # never mix the classes
    per_group = SLICES // len(groups)
    for g, members in enumerate(groups):
        ids = np.flatnonzero(members)
        ids = ids[np.argsort(z[ids], kind="stable")]
        number[ids] = 1 + g * per_group + np.arange(len(ids)) * per_group // len(ids)
    return number


# --- compute ------------------------------------------------------------
x, y, z = simulate(np.random.default_rng(SEED))
number = cut_into_slices(z)
inside = np.array([corr(x[number == k], y[number == k]) for k in range(1, SLICES + 1)])
overall = corr(x, y)
theory, theory_partial = THEORY[STRUCTURE]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["slice", "colour"], ["bars", "bars"]], figsize=(10, 8),
                             height_ratios=[1.7, 1], layout="constrained")
fig.suptitle(f"{STRUCTURE}:   {ARROWS[STRUCTURE]}")
edge = np.clip(1.02 * max(abs(x).max(), abs(y).max()), 3.5, 7)
line = np.array([-edge, edge])
chosen = number == SLICE
for points, size, color, style, name in [(np.full(N, True), 6, "0.7", "k--", "all points"),
                                         (chosen, 12, "C0", "C0-", f"Z-slice {SLICE}")]:
    u, v = x[points], y[points]
    slope = corr(u, v) * v.std() / u.std()
    ax["slice"].scatter(u, v, s=size, color=color, label=name)
    ax["slice"].plot(line, v.mean() + slope * (line - u.mean()), style, lw=2, label=f"trend, {name}")
ax["slice"].set_title("condition on Z: look at one slice only")
ax["slice"].legend(loc="upper left", fontsize=8, frameon=True)
dots = ax["colour"].scatter(x, y, c=(z - z.mean()) / z.std(), s=9, cmap="coolwarm", vmin=-2, vmax=2)
ax["colour"].set_title("every point coloured by Z")
fig.colorbar(dots, ax=ax["colour"], label="Z (standardised)")
for key in ("slice", "colour"):
    ax[key].set(xlabel="X", ylabel="Y", xlim=line, ylim=line)

bars = ax["bars"]
bars.bar(0, overall, 0.75, color="0.5")
bars.bar(range(1, SLICES + 1), inside, 0.75, color=["C0" if k == SLICE else "#a8cbf2" for k in range(1, SLICES + 1)])
bars.axhline(0, color="0.4", lw=1)
bars.axhline(theory, color="k", ls=":", label="theory: corr(X, Y)")
bars.axhline(theory_partial, color="C1", ls="--", lw=2, label="theory: given the exact Z")
bars.set(title="correlation of X and Y overall and inside each slice of Z", ylim=(-1, 1), ylabel="correlation",
         xticks=range(SLICES + 1), xticklabels=["all", *(f"slice {k}" for k in range(1, SLICES + 1))])
bars.legend(loc="lower right", ncols=2)

print(f"structure                        {STRUCTURE}, strength {s:g}")
print(f"corr(X, Y), all points           {overall:.3f}   theory {theory:.3f}")
print(f"partial correlation given Z      {partial_corr(x, y, z):.3f}   theory {theory_partial:.3f}")
print(f"corr inside slice {SLICE}              {inside[SLICE - 1]:.3f}   ({chosen.sum()} points)")
print(f"mean corr over the {SLICES} slices     {inside.mean():.3f}")
plt.show()
