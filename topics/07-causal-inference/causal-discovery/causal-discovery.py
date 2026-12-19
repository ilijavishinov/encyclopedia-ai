"""Causal discovery: PC algorithm & NOTEARS.

Simulates data from a known causal graph and tries to recover the graph, either
with independence tests (PC) or with smooth optimization over weights (NOTEARS).
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "diamond"    # "diamond", "collider", "chain" or "hidden cause"
METHOD = "PC"        # "PC" or "NOTEARS"
N = 500              # sample size
STRENGTH = 0.7       # strength of every arrow
ALPHA = 0.01         # PC: significance level of the tests
RESCALE = False      # give every variable variance 1 first
SEED = 1

GRAPHS = {           # name: (arrows, children of a hidden cause, node positions)
    "diamond": (["AB", "AC", "BD", "CD", "DE"], "", [(1, 3), (0, 2), (2, 2), (1, 1), (1, 0)]),
    "collider": (["AC", "BC", "CD", "DE"], "", [(0, 3), (2, 3), (1, 2), (1, 1), (1, 0)]),
    "chain": (["AB", "BC", "CD", "DE"], "", [(0, 3), (0.5, 1), (1, 3), (1.5, 1), (2, 3)]),
    "hidden cause": (["AB", "BC", "ED"], "BD", [(0, 3), (0.5, 1.5), (0, 0), (1.5, 1.5), (2, 3)]),
}
NAMES = "ABCDE"
arrows, hidden, position = GRAPHS[GRAPH]
d = len(NAMES)
truth = np.zeros((d, d), bool)
for a, b in arrows:
    truth[NAMES.index(a), NAMES.index(b)] = True


def simulate(rng):
    """x = xW + noise, so x = noise (I - W)^-1."""
    noise = rng.normal(size=(N, d))
    noise[:, [NAMES.index(v) for v in hidden]] += 1.3 * rng.normal(size=(N, 1))
    X = noise @ np.linalg.inv(np.eye(d) - STRENGTH * truth)
    return X / X.std(0) if RESCALE else X - X.mean(0)


def p_value(C, i, j, held):
    """Test of zero partial correlation between i and j given the held variables."""
    precision = np.linalg.inv(C[np.ix_([i, j, *held], [i, j, *held])])
    r = -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1])
    return 2 * norm.sf(abs(np.arctanh(r)) * np.sqrt(N - len(held) - 3))


def pc(C):
    """Returns the graph (both directions True = undirected) and the largest p-value per pair."""
    edge = ~np.eye(d, dtype=bool)
    separator, evidence = {}, {}
    for size in range(d - 1):                        # hold 0, 1, 2, ... neighbours fixed
        neighbours = [set(np.flatnonzero(row)) for row in edge]
        for i, j in combinations(range(d), 2):
            candidates = [*combinations(sorted(neighbours[i] - {j}), size),
                          *combinations(sorted(neighbours[j] - {i}), size)]
            for held in candidates if edge[i, j] else []:
                p = p_value(C, i, j, held)
                if p > evidence.get((i, j), (-1,))[0]:
                    evidence[i, j] = p, held
                if p > ALPHA:                        # independent: no direct link
                    edge[i, j] = edge[j, i] = False
                    separator[i, j] = held
                    break

    linked = edge | edge.T
    for (i, j), held in separator.items():           # i - k - j, and k did not separate them: collider
        for k in np.flatnonzero(linked[i] & linked[j]):
            if k not in held:
                for cause in (i, j):
                    if edge[cause, k]:               # keep the first arrow if two colliders disagree
                        edge[k, cause] = False

    def directed(a, b):
        return edge[a, b] and not edge[b, a]

    changed = True
    while changed:                                   # Meek's rules 1 and 2 (enough for these graphs)
        changed = False
        for a, b in zip(*np.nonzero(edge & edge.T)):
            new_collider = any(directed(c, a) and not linked[c, b] for c in range(d) if c != b)
            cycle = any(directed(a, c) and directed(c, b) for c in range(d))
            if edge[b, a] and edge[a, b] and (new_collider or cycle):
                edge[b, a], changed = False, True
    return edge, evidence


def notears(C, sparsity=0.05):
    """Least squares + L1 penalty, with the smooth constraint h(W) = tr exp(W∘W) - d = 0."""
    multiplier, penalty, free = 0.0, 1.0, np.tile(~np.eye(d, dtype=bool).ravel(), 2)

    def objective(v):                                # W = positive part - negative part
        W = (v[:d * d] - v[d * d:]).reshape(d, d)
        E = expm(W * W)
        h = np.trace(E) - d
        R = np.eye(d) - W
        loss = 0.5 * np.trace(R.T @ C @ R) + sparsity * v.sum() + multiplier * h + penalty / 2 * h**2
        slope = (-C @ R + (multiplier + penalty * h) * 2 * W * E.T).ravel()
        return loss, np.r_[slope, -slope] + sparsity

    v = np.zeros(2 * d * d)
    for _ in range(12):                              # augmented Lagrangian: tighten the constraint
        v = minimize(objective, v, jac=True, bounds=[(0, None if f else 0) for f in free]).x
        W = (v[:d * d] - v[d * d:]).reshape(d, d)
        h = np.trace(expm(W * W)) - d
        multiplier, penalty = multiplier + penalty * h, min(penalty * 6, 1e6)
    return W, h


# --- compute ------------------------------------------------------------
C = np.cov(simulate(np.random.default_rng(SEED)).T, bias=True)
if METHOD == "PC":
    learned, evidence = pc(C)
else:
    W, h = notears(C)
    learned = abs(W) > 0.3


def verdict(i, j):
    if not (learned[i, j] or learned[j, i]):
        return "missed"
    if not (truth[i, j] or truth[j, i]):
        return "false link"
    if learned[i, j] and learned[j, i]:
        return "direction unknown"
    return "right arrow" if learned[i, j] == truth[i, j] else "reversed"


COLORS = {"right arrow": "C2", "direction unknown": "C0", "reversed": "C3", "false link": "C7",
          "missed": "0.8"}
either = learned | learned.T | truth | truth.T
links = {(i, j): verdict(i, j) for i, j in combinations(range(d), 2) if either[i, j]}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), width_ratios=[1, 1, 1.5], layout="constrained")
left, middle, right = axes
for ax, graph, title in [(left, truth, "truth"), (middle, learned, f"learned by {METHOD}")]:
    for i, j in combinations(range(d), 2):
        if graph[i, j] or graph[j, i]:
            start, end = (i, j) if graph[i, j] else (j, i)
            style = "-" if graph[i, j] and graph[j, i] else "-|>"
            color = "k" if graph is truth else COLORS[links[i, j]]
            ax.annotate("", position[end], position[start],
                        arrowprops=dict(arrowstyle=style, color=color, lw=2.2, shrinkA=13, shrinkB=13))
    ax.scatter(*zip(*position), s=480, color="C6", zorder=3)
    for name, (x, y) in zip(NAMES, position):
        ax.text(x, y, name, ha="center", va="center", color="white", weight="bold", zorder=4)
    ax.set(title=title, xlim=(-0.3, 2.3), ylim=(-0.4, 3.4))
    ax.axis("off")
for name in dict.fromkeys(links.values()):
    middle.plot([], color=COLORS[name], label=name)
middle.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2)

if METHOD == "PC":
    labels = []
    for row, ((i, j), (p, held)) in enumerate(sorted(evidence.items(), reverse=True)):
        color = "C1" if truth[i, j] or truth[j, i] else "C0"
        right.plot(max(np.log10(p + 1e-300), -12), row, "o", color=color)
        labels.append(f"{NAMES[i]}–{NAMES[j]}" + (" | " + "".join(NAMES[k] for k in held) if held else ""))
    right.axvspan(np.log10(ALPHA), 0.3, color="C2", alpha=0.15)
    right.set(title="largest p-value per pair (green: link removed)", xlabel="log₁₀ p (cut off at −12)",
              yticks=range(len(labels)), yticklabels=labels)
    right.plot([], "o", color="C1", label="truly linked")
    right.plot([], "o", color="C0", label="not linked")
    right.legend(loc="center")
else:
    right.imshow(W, cmap="RdBu_r", vmin=-1, vmax=1)
    for i, j in zip(*np.nonzero(abs(W) > 0.02)):
        right.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center")
    right.grid(False)
    right.set(title="learned weights (row → column)", xticks=range(d), xticklabels=NAMES, yticks=range(d),
              yticklabels=NAMES)

print(f"{METHOD} on the {GRAPH} graph, n = {N}")
for (i, j), what in links.items():
    mark = {(True, True): "--", (True, False): "->", (False, True): "<-"}.get(
        (bool(learned[i, j]), bool(learned[j, i])), "  ")
    print(f"  {NAMES[i]} {mark} {NAMES[j]}   {what}")
print(f"standard deviations: {', '.join(f'{s:.1f}' for s in np.sqrt(np.diag(C)))}")
if METHOD == "NOTEARS":
    print(f"cycle measure h(W) = {h:.1e}")
plt.show()
