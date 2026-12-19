"""Graph generation: draw new graphs that obey the rules of a training set.

Compares all edges at once, discrete diffusion with more and more steps (the
idea of DiGress) and one edge at a time. The family of graphs is so small that
the perfect denoiser can be computed exactly, without a neural network.
"""
from itertools import combinations, permutations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "ring"      # ring, cube, squares, mix (ring or cube)
STEPS = 16           # denoising steps for the pictures
MODEL_ERROR = 0.0    # 0 = perfect prediction, 1 = only knows the edge density
SAMPLES = 400        # graphs per setting
SEED = 3

PAIRS = list(combinations(range(8), 2))                   # the 28 possible edges
SQUARES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]
SHAPES = {"ring": [(i, (i + 1) % 8) for i in range(8)], "squares": SQUARES,
          "cube": SQUARES + [(i, i + 4) for i in range(4)]}


def all_numberings(edges):
    """The same graph under every numbering of its nodes: one row of 28 zeros and ones each."""
    index = np.zeros((8, 8), int)
    for k, (a, b) in enumerate(PAIRS):
        index[a, b] = index[b, a] = k
    names = np.array(list(permutations(range(8))))
    rows = np.zeros((len(names), 28), np.uint8)
    for a, b in edges:
        rows[np.arange(len(names)), index[names[:, a], names[:, b]]] = 1
    return np.unique(rows, axis=0).astype(float)


def keep_probability(t, T):
    """Chance that an edge still has its original value after t of T noise steps."""
    return np.cos(np.pi / 2 * t / T) ** 2 if t < T else 0.0


def spoil(p):
    """Mix the plain edge density into a perfect prediction, to imitate an imperfect network."""
    return (1 - MODEL_ERROR) * p + MODEL_ERROR * density


def predict(x, keep):
    """P(edge in the clean graph | noisy graph x), by Bayes' rule over the whole family."""
    if_edge, if_none = np.clip([keep + (1 - keep) * density, (1 - keep) * density], 1e-300, 1 - 1e-16)
    log_w = (np.log(weight)
             + (x * np.log(if_edge / if_none) + (1 - x) * np.log((1 - if_edge) / (1 - if_none))) @ family.T)
    w = np.exp(log_w - log_w.max(1, keepdims=True))
    return spoil(w @ family / w.sum(1, keepdims=True))


def diffusion(T, count):
    """Start from random graphs and denoise in T steps. Returns all states and all predictions."""
    x = (rng.uniform(size=(count, 28)) < density).astype(float)
    states, predictions = [x], []
    for t in range(T, 0, -1):
        now, before = keep_probability(t, T), keep_probability(t - 1, T)
        p = predict(x, now)
        step = now / before                               # chance that the last noise step changed nothing
        seen = lambda z: step * (x == z) + (1 - step) * np.where(x == 1, density, 1 - density)
        chance = 0
        for clean, p_clean in [(1, p), (0, 1 - p)]:       # average over the predicted clean value
            prior = before * clean + (1 - before) * density
            one, zero = seen(1) * prior, seen(0) * (1 - prior)
            chance = chance + p_clean * one / np.maximum(one + zero, 1e-300)
        x = (rng.uniform(size=x.shape) < chance).astype(float)    # all edges independently
        states.append(x)
        predictions.append(p)
    return states, predictions


def one_by_one(count):
    """Decide edge after edge; each decision knows all earlier ones."""
    result = np.zeros((count, 28))
    for g in range(count):
        fits = np.ones(len(family), bool)                 # family members that agree with the choices so far
        for k in range(28):
            p = (weight * fits) @ family[:, k] / (weight @ fits) if fits.any() else density
            result[g, k] = rng.uniform() < spoil(p)
            fits &= family[:, k] == result[g, k]
    return result


def is_valid(graphs):
    return (graphs @ family.T == np.maximum(graphs.sum(1, keepdims=True), family.sum(1))).any(1)


def layout(x):
    """Force-directed drawing, the best of 6 starts."""
    A = np.zeros((8, 8))
    for (a, b), on in zip(PAIRS, x):
        A[a, b] = A[b, a] = on
    best, best_gap = None, -1
    for _ in range(6):
        P = rng.normal(size=(8, 2))
        for it in range(200):
            diff = P[:, None] - P
            force = (diff * (0.22 / ((diff**2).sum(-1) + 1e-3) - 0.75 * A)[..., None]).sum(1) - 0.12 * P
            size = np.linalg.norm(force, axis=1, keepdims=True) + 1e-9
            P = P + force / size * np.minimum(size, 0.25 * (1 - it / 200) + 0.005)
        P = (P - P.mean(0)) / np.linalg.norm(P - P.mean(0), axis=1).max()
        gap = min(np.linalg.norm(P[a] - P[b]) for a, b in PAIRS)
        if gap > best_gap:
            best, best_gap = P, gap
    return best


def draw(ax, x, P, color, title="", strength=None):
    for k, (a, b) in enumerate(PAIRS):
        s = x[k] if strength is None else strength[k]
        if s > 0.02:
            ax.plot(*P[[a, b]].T, color=color, lw=2 if strength is None else 0.5 + 4 * s, alpha=min(1, 1.1 * s))
    ax.scatter(*P.T, s=16, color="0.35", zorder=3)
    ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


rng = np.random.default_rng(SEED)
parts = [all_numberings(SHAPES[name]) for name in (["ring", "cube"] if FAMILY == "mix" else [FAMILY])]
family = np.vstack(parts)
weight = np.concatenate([np.full(len(p), 1 / len(p) / len(parts)) for p in parts])
density = (weight @ family).mean()

# --- how many generated graphs are valid? -------------------------------
step_counts = [1, 2, 4, 8, 16, 32]
valid = [is_valid(diffusion(T, SAMPLES)[0][-1]).mean() for T in step_counts]
valid_auto = is_valid(one_by_one(SAMPLES)).mean()

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10, 8.5), layout="constrained")
grid = fig.add_gridspec(4, 6, height_ratios=[1, 1, 1, 1.7])
states, predictions = diffusion(STEPS, 6)
P = layout(states[-1][0])
for c, i in enumerate(np.linspace(0, STEPS, 6).round().astype(int)):
    draw(fig.add_subplot(grid[0, c]), states[i][0], P, "0.4", f"after step {i}")
    draw(fig.add_subplot(grid[1, c]), None, P, "C0", "prediction", predictions[min(i, STEPS - 1)][0])
for c, (x, ok) in enumerate(zip(states[-1], is_valid(states[-1]))):
    draw(fig.add_subplot(grid[2, c]), x, layout(x), "C2" if ok else "C7", "valid" if ok else "not valid")
ax = fig.add_subplot(grid[3, :])
ax.plot(range(6), valid, "o-", color="C0", label="denoising")
ax.axhline(valid_auto, color="C1", ls="--", label="one edge at a time")
ax.set_xticks(range(6), step_counts)
ax.set(xlabel="denoising steps (1 = all edges at once)", ylabel="valid graphs", ylim=(-0.03, 1.06))
ax.legend()

print(f"{FAMILY}: {len(family)} graphs in the family, {density:.0%} of all pairs linked, model error {MODEL_ERROR:.0%}")
for T, v in zip(step_counts, valid):
    print(f"denoising, {T:2d} steps: {v:6.1%} valid")
print(f"one edge at a time : {valid_auto:6.1%} valid")
plt.show()
