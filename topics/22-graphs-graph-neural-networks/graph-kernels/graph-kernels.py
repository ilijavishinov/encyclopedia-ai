"""Graph kernels: comparing whole graphs by counting shared pieces.

Computes the Weisfeiler-Leman, random walk, shortest path and graphlet kernels from
scratch and classifies five families of small graphs with a kernel classifier.
"""
from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KERNEL = "WL"        # WL, walks, paths, graphlets (for the heat map)
ROUNDS = 2           # WL rounds h
DISCOUNT = 0.3       # walk discount, as a share of the largest allowed value
MOVED = 2            # links moved to random places in every graph
SEED = 11
FAMILIES = ["ring", "tree", "ladder", "hub", "two cliques"]
EACH, MAX_ROUNDS = 12, 6

rng = np.random.default_rng(SEED)


def make_graph(family):
    n = int(rng.integers(9, 15))
    link = lambda a, b: frozenset((int(a), int(b)))
    if family == "ring":
        r = n - rng.integers(0, 3)
        links = {link(i, (i + 1) % r) for i in range(r)} | {link(i, rng.integers(i)) for i in range(r, n)}
    elif family == "tree":
        links = {link(i, max(0, i - 1 - rng.integers(0, 3))) for i in range(1, n)}
    elif family == "ladder":
        h = n // 2
        links = {link(i, i + h) for i in range(h)} | {link(i, i + 1) for i in range(h - 1)}
        links |= {link(i + h, i + h + 1) for i in range(h - 1)} | ({link(n - 1, 0)} if n % 2 else set())
    elif family == "hub":
        links = {link(i, 0 if i <= n - 3 else 1 + rng.integers(0, n - 3)) for i in range(1, n)}
        links |= {link(*rng.choice(np.arange(1, n), 2, replace=False)) for _ in range(2)}
    else:
        c = int(rng.integers(4, 6))
        links = {link(i, j) for i, j in combinations(range(c), 2)}
        links |= {link(i + c, j + c) for i, j in combinations(range(min(c, n - c)), 2)} | {link(c - 1, c)}
        links |= {link(i, i + 1) for i in range(2 * c - 1, n - 1)}
    for _ in range(MOVED):
        links.remove(sorted(links, key=sorted)[rng.integers(len(links))])
        size = len(links)
        while len(links) == size:
            links.add(link(*rng.choice(n, 2, replace=False)))
    A = np.zeros((n, n), int)
    for a, b in links:
        A[a, b] = A[b, a] = 1
    return A


# --- what each kernel counts --------------------------------------------
def wl_colours(graphs):
    """For every round: how often each colour occurs in each graph."""
    colours, rounds, names = [[0] * len(A) for A in graphs], [], {}
    for i in range(MAX_ROUNDS + 1):
        rounds.append([Counter(c) for c in colours])
        colours = [[names.setdefault((i, c[v], tuple(sorted(c[u] for u in np.flatnonzero(A[v])))),
                                     len(names) + 1)
                    for v in range(len(A))] for A, c in zip(graphs, colours)]
    return rounds


def walk_counts(A, longest=40):
    w, counts = np.ones(len(A)), []
    for _ in range(longest):
        counts.append(w.sum())
        w = A @ w
    return counts


def distance_counts(A):
    reach, seen, counts = np.eye(len(A), dtype=int), np.eye(len(A), dtype=bool), np.zeros(15)
    for d in range(1, 15):
        reach = (reach @ A > 0).astype(int)
        counts[d] = (reach.astype(bool) & ~seen).sum() / 2
        seen |= reach.astype(bool)
    counts[0] = (~seen).sum() / 2                             # pairs without any path
    return counts


def graphlet_counts(A):
    """Connected patterns of 3 and 4 nodes, recognised by their sorted degrees."""
    counts = Counter()
    for size in (3, 4):
        for nodes in combinations(range(len(A)), size):
            degrees = A[np.ix_(nodes, nodes)].sum(0)
            if degrees.min() > 0 and degrees.sum() >= 2 * size - 2:
                counts[tuple(np.sort(degrees))] += 1
    return counts


def gram(features):
    """Dot products of all pairs, scaled so that every graph has similarity 1 with itself."""
    patterns = sorted({p for f in features for p in f})
    place = {p: k for k, p in enumerate(patterns)}
    F = np.zeros((len(features), len(patterns)))
    for row, f in zip(F, features):
        for p, count in f.items():
            row[place[p]] = count
    K = F @ F.T
    return K / np.sqrt(np.outer(np.diag(K), np.diag(K)))


def accuracy(K):
    """Kernel ridge classifier, one family against the rest; 12 folds with one graph per family."""
    fold, Y, best = np.arange(len(K)) % EACH, np.eye(len(FAMILIES))[family] - 0.2, 0
    for ridge in (0.1, 0.003, 0.0001):
        hits = 0
        for f in range(EACH):
            new, old = fold == f, fold != f
            inner = K[np.ix_(old, old)] + ridge * np.eye(old.sum())
            scores = K[np.ix_(new, old)] @ np.linalg.solve(inner, Y[old])
            hits += (np.round(scores, 6).argmax(1) == family[new]).sum()
        best = max(best, hits / len(K))
    return best


# --- compute ------------------------------------------------------------
family = np.repeat(np.arange(len(FAMILIES)), EACH)
graphs = [make_graph(FAMILIES[f]) for f in family]
rounds = wl_colours(graphs)
wl = [gram([sum((r[g] for r in rounds[:h + 1]), Counter()) for g in range(len(graphs))])
      for h in range(MAX_ROUNDS + 1)]
rate = np.sqrt(DISCOUNT) / max(A.sum(0).max() for A in graphs)
kernels = {"WL": wl[ROUNDS],
           "walks": gram([{k: c * rate**k for k, c in enumerate(walk_counts(A))} for A in graphs]),
           "paths": gram([dict(enumerate(distance_counts(A))) for A in graphs]),
           "graphlets": gram([graphlet_counts(A) for A in graphs])}
result = {name: accuracy(K) for name, K in kernels.items()}
wl_result = [accuracy(K) for K in wl]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
K = kernels[KERNEL]
picture = left.imshow(K, cmap="Blues", vmin=np.quantile(K, 0.03), vmax=1)
fig.colorbar(picture, ax=left, shrink=0.8, label="similarity")
for k in range(1, len(FAMILIES)):
    left.axhline(k * EACH - 0.5, color="w")
    left.axvline(k * EACH - 0.5, color="w")
middle = np.arange(len(FAMILIES)) * EACH + EACH / 2
left.set(title=f"Gram matrix of {len(graphs)} graphs, {KERNEL} kernel", xticks=middle, yticks=middle,
         xticklabels=FAMILIES, yticklabels=FAMILIES)
left.grid(False)
right.plot(wl_result, "o-", label="Weisfeiler-Leman")
for name, color in [("walks", "C1"), ("paths", "C2"), ("graphlets", "C6")]:
    right.axhline(result[name], color=color, label=name)
right.axhline(1 / len(FAMILIES), color="0.5", ls=":", label="guessing")
right.set(title="graphs assigned to the right family", xlabel="WL rounds h",
          ylabel="accuracy", ylim=(0, 1.02))
right.legend(loc="lower right", ncols=2)

same = (family[:, None] == family) & ~np.eye(len(family), dtype=bool)
print(f"{len(graphs)} graphs, {MOVED} links moved in each\n")
print(f"{'kernel':<12}{'same family':>12}{'other family':>14}{'accuracy':>10}")
for name, K in kernels.items():
    different = K[family[:, None] != family].mean()
    print(f"{name:<12}{K[same].mean():>12.2f}{different:>14.2f}{result[name]:>10.0%}")
print("\nWL accuracy by number of rounds:", "  ".join(f"h={h}: {a:.0%}" for h, a in enumerate(wl_result)))
plt.show()
