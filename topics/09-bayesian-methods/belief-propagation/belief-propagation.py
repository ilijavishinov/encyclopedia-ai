"""Belief propagation: exact on trees, useful on loops.

Passes messages between two-valued nodes until they settle and compares the
resulting beliefs with the exact marginals from listing all configurations.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "tree"         # chain, tree, loop of 6, loop of 3, grid
COUPLINGS = "attract"  # attract, conflicting (some lines repel)
STRENGTH = 0.8         # |J|
DAMPING = 0.0          # share of the old message that is kept
ROUNDS = 150
FIELD = 0.6            # strength of a piece of local evidence


def circle(n):
    return [(2 * np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)) for i in range(n)]


def cells(w, h):
    lines = [(r * w + c, r * w + c + step) for r in range(h) for c in range(w)
             for step, fits in [(1, c < w - 1), (w, r < h - 1)] if fits]
    return [(c, -r) for r in range(h) for c in range(w)], lines


GRAPHS = {    # positions, lines, evidence {node: +1 or -1}, lines that repel in the conflicting version
    "chain": ([(i, 0.2 * (i % 2)) for i in range(7)], [(i, i + 1) for i in range(6)], {0: 1}, [1, 4]),
    "tree": ([(0, 1.1), (-1.7, 0.2), (1.7, 0.2), (-2.6, -1), (-1.7, -1.2), (-0.8, -1), (0.9, -1), (2.5, -1), (0, 0)],
             [(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (0, 8)], {3: 1, 7: -1}, [1, 4, 7]),
    "loop of 6": (circle(6), [(i, (i + 1) % 6) for i in range(6)], {0: 1}, [0]),
    "loop of 3": (circle(3), [(0, 1), (1, 2), (2, 0)], {0: 1}, [0]),
    "grid": (*cells(3, 3), {0: 1}, [3, 8]),
}
position, lines, evidence, repelling = GRAPHS[GRAPH]
n = len(position)
h = np.zeros(n)
for node, sign in evidence.items():
    h[node] = sign * FIELD
J = np.full(len(lines), STRENGTH)
if COUPLINGS == "conflicting":
    J[repelling] *= -1


def exact():
    """Exact marginals and log Z: the cost doubles with every node."""
    x = np.array(list(product([-1, 1], repeat=n)))
    log_score = x @ h + sum(j * x[:, a] * x[:, b] for j, (a, b) in zip(J, lines))
    score = np.exp(log_score)
    return (score[:, None] * (x > 0)).sum(0) / score.sum(), np.log(score.sum())


# every line carries two messages, one per direction; number k and its reverse k ^ 1
source = np.array([end for a, b in lines for end in (a, b)])
target = np.array([end for a, b in lines for end in (b, a)])
weight = np.tanh(np.repeat(J, 2))
reverse = np.arange(len(source)) ^ 1


def total_input(u):
    """Own evidence plus all incoming messages (half the log-odds of +1)."""
    return h + np.bincount(target, weights=u, minlength=n)


def belief(u):
    return 1 / (1 + np.exp(-2 * total_input(u)))


# --- compute ------------------------------------------------------------
truth, log_z = exact()
u = np.zeros(len(source))
errors, changes = [np.abs(belief(u) - truth).max()], []
for _ in range(ROUNDS):
    opinion = total_input(u)[source] - u[reverse]        # everything heard, except from the receiver itself
    new = DAMPING * u + (1 - DAMPING) * np.arctanh(weight * np.tanh(opinion))
    changes.append(np.abs(new - u).max())
    u = new
    errors.append(np.abs(belief(u) - truth).max())
    if changes[-1] < 1e-5:
        break
b = belief(u)
confidence = lambda p: np.maximum(p, 1 - p).mean()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "graph"], ["bars", "error"]], figsize=(9, 7.5),
                             height_ratios=[1.4, 1], layout="constrained")
xy, names = np.array(position, float), "ABCDEFGHI"[:n]
for j, (p, q) in zip(J, lines):
    ax["graph"].plot(*xy[[p, q]].T, color="0.6" if j > 0 else "C1", ls="-" if j > 0 else "--", lw=2, zorder=1)
for k, message in enumerate(u):                          # final messages, each drawn on its own side of the line
    step = xy[target[k]] - xy[source[k]]
    side = np.array([-step[1], step[0]]) / np.hypot(*step) * 0.09
    if abs(message) > 0.004:
        style = dict(arrowstyle="-|>", color="C0" if message > 0 else "C1", lw=1 + 4 * min(1, abs(message)))
        start = xy[source[k]] + side
        ax["graph"].annotate("", start + 0.7 * step, start + 0.35 * step, arrowprops=style, zorder=2)
ring = [3 if h[i] else 1 for i in range(n)]
ax["graph"].scatter(*xy.T, s=1200, c=b, cmap="RdBu", vmin=0, vmax=1, edgecolor="k", linewidths=ring, zorder=3)
for i, p in enumerate(xy):
    ax["graph"].text(*p, f"{names[i]}\n{b[i]:.0%}", ha="center", va="center", fontsize=9, zorder=4)
ax["graph"].set_title("beliefs and final messages (blue favours +1, orange -1; thick ring = own evidence)")
ax["graph"].margins(0.12)
ax["graph"].axis("off")

ax["bars"].bar(np.arange(n) - 0.2, truth, 0.4, color="C2", label="exact")
ax["bars"].bar(np.arange(n) + 0.2, b, 0.4, color="C6", label="belief propagation")
ax["bars"].axhline(0.5, color="0.5", ls=":")
ax["bars"].set(title="P(node = +1)", xticks=range(n), xticklabels=list(names), ylim=(0, 1.15))
ax["bars"].legend(ncols=2, loc="upper center")
ax["error"].semilogy(np.maximum(errors, 1e-9), color="C6", label="largest error of a belief")
ax["error"].semilogy(range(1, len(changes) + 1), np.maximum(changes, 1e-9), color="C3", label="largest change of a message")
ax["error"].set(title="convergence", xlabel="round")
ax["error"].legend()

print(f"{GRAPH}, {COUPLINGS}, |J| = {STRENGTH}, damping {DAMPING}")
print(f"rounds              {len(changes)} ({'converged' if changes[-1] < 1e-5 else 'NOT converged'})")
print(f"largest error       {errors[-1]:.2g}")
print(f"average confidence  exact {confidence(truth):.1%}, belief propagation {confidence(b):.1%}")
print("exact               " + " ".join(f"{p:.2f}" for p in truth))
print("belief propagation  " + " ".join(f"{p:.2f}" for p in b))
print(f"log Z (exact)       {log_z:.3f}")
plt.show()
