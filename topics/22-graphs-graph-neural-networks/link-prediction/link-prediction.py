"""Link prediction: which missing edges come next?

Hides some edges of a network, scores all unconnected pairs with six classic
methods, and tests them against easy and against hard wrong answers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "friends"  # friends, hubs, shop, karate
SCORE = "common neighbours"  # score used for the bets in the drawing, any key of score_all()
HIDDEN = 0.15        # share of the edges that is hidden
BETS = 12
DIMENSIONS = 6       # length of the node vectors
REPEATS = 6          # different ways of hiding edges
SEED = 12

KARATE = """2-1 3-1 3-2 4-1 4-2 4-3 5-1 6-1 7-1 7-5 7-6 8-1 8-2 8-3 8-4 9-1 9-3 10-3 11-1 11-5 11-6 12-1 13-1 13-4
14-1 14-2 14-3 14-4 17-6 17-7 18-1 18-2 20-1 20-2 22-1 22-2 26-24 26-25 28-3 28-24 28-25 29-3 30-24 30-27 31-2 31-9
32-1 32-25 32-26 32-29 33-3 33-9 33-15 33-16 33-19 33-21 33-23 33-24 33-30 33-31 33-32 34-9 34-10 34-14 34-15 34-16
34-19 34-20 34-21 34-23 34-24 34-27 34-28 34-29 34-30 34-31 34-32 34-33"""


def make_network(rng):
    """Adjacency matrix of one of the four networks."""
    n = 34 if NETWORK == "karate" else 80
    A = np.zeros((n, n))

    def link(a, b):
        if a != b:
            A[a, b] = A[b, a] = 1

    if NETWORK == "karate":
        for edge in KARATE.split():
            link(*(int(v) - 1 for v in edge.split("-")))
    elif NETWORK == "hubs":                       # every new node links to 3 nodes, popular ones preferred
        for v in range(1, n):
            p = (A[:v].sum(1) + 0.5) ** 2
            for u in rng.choice(v, min(v, 3), replace=False, p=p / p.sum()):
                link(v, u)
    elif NETWORK == "shop":                       # buyers 0-39, products 40-79, 8 taste groups
        for b in range(40):
            for p in range(40, 80):
                if rng.uniform() < (0.7 if b % 8 == p % 8 else 0.03):
                    link(b, p)
    else:                                         # friends: mostly befriend a friend of a friend
        for v in range(1, n):
            link(v, max(0, v - 1 - rng.integers(6)))
        while A.sum() < 2 * 260:
            v = rng.integers(n)
            if rng.uniform() < 0.07:
                link(v, rng.integers(n))
            else:
                link(v, rng.choice(np.flatnonzero(A[rng.choice(np.flatnonzero(A[v]))])))
    return A


def score_all(A):
    """Every score as a table over all pairs, computed from the visible edges only."""
    degree = A.sum(1)
    A2, A3 = A @ A, A @ A @ A
    lam, U = np.linalg.eigh(A)
    top = np.argsort(-lam)[:DIMENSIONS]           # best low-rank copy of the adjacency matrix
    return {
        "common neighbours": A2,
        "Adamic-Adar": A / np.log(np.maximum(degree, 2)) @ A,
        "degree product": np.outer(degree, degree),
        "paths of length 3": A3,
        "Katz": sum(0.05**k * np.linalg.matrix_power(A, k) for k in range(1, 5)),
        "node vectors": U[:, top] * lam[top] @ U[:, top].T,
    }


def auc(positive, negative):
    """Chance that a true edge scores higher than a wrong pair (ties count half)."""
    negative = np.sort(negative)
    below = np.searchsorted(negative, positive - 1e-9)
    below_or_equal = np.searchsorted(negative, positive + 1e-9)
    return (below + below_or_equal).mean() / 2 / len(negative)


def layout(A, rng, rounds=250):
    """Force-directed drawing: links pull, all pairs push."""
    P, k = rng.normal(0, 0.5, (len(A), 2)), 1.1 / np.sqrt(len(A))
    for t in range(rounds):
        diff = P[:, None] - P
        d = np.sqrt((diff**2).sum(-1) + 1e-6)
        force = (diff * (k**2 / d**2 - 0.35 * A * d / k)[..., None]).sum(1) - 0.08 * P
        length = np.linalg.norm(force, axis=1, keepdims=True)
        P += force / length * np.minimum(length, 0.1 * (1 - t / rounds) + 0.002)
    return P


# --- hide edges, score, compare -----------------------------------------
rng = np.random.default_rng(SEED)
A = make_network(rng)
n, (row, col) = len(A), np.triu_indices(len(A), 1)
is_edge = A[row, col] > 0
results, hits, example = {}, {}, None
for repeat in range(REPEATS):
    hidden = rng.permutation(np.flatnonzero(is_edge))[:max(2, round(HIDDEN * is_edge.sum()))]
    visible = A.copy()
    visible[row[hidden], col[hidden]] = visible[col[hidden], row[hidden]] = 0
    candidates = np.flatnonzero(visible[row, col] == 0)
    negatives = np.flatnonzero(~is_edge)
    scores = score_all(visible)
    nearby = scores["paths of length 3" if NETWORK == "shop" else "common neighbours"][row, col] > 0
    for name, table in scores.items():
        s = table[row, col]
        results.setdefault(name, []).append((auc(s[hidden], s[negatives]), auc(s[hidden], s[negatives][nearby[negatives]])))
        order = candidates[np.lexsort((rng.uniform(size=len(candidates)), -s[candidates]))]   # ties at random
        hits.setdefault(name, []).append(np.cumsum(is_edge[order[:40]]))
        if repeat == 0 and name == SCORE:
            example = visible, hidden, order[:BETS]
results = {name: np.mean(r, 0) for name, r in results.items()}
hits = {name: np.mean(h, 0) for name, h in hits.items()}
guessing = len(hidden) / len(candidates)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["net", "net"], ["auc", "hits"]], figsize=(9.5, 8.5), height_ratios=[1.5, 1], layout="constrained")
visible, hidden, bets = example
P = layout(A, rng)
for a, b in np.argwhere(np.triu(visible)):
    ax["net"].plot(*P[[a, b]].T, color="0.8", lw=0.8, zorder=1)
for e in hidden:
    ax["net"].plot(*P[[row[e], col[e]]].T, color="C0", lw=1.2, ls=":", zorder=2)
for e in bets:
    ax["net"].plot(*P[[row[e], col[e]]].T, color="C2" if is_edge[e] else "C7", lw=3.5 if is_edge[e] else 1.8, zorder=3)
ax["net"].scatter(*P.T, s=14 + 6 * A.sum(1), color="0.45", edgecolor="white", zorder=4)
for style, label in [(dict(color="0.8"), "visible edge"), (dict(color="C0", ls=":"), "hidden edge"),
                     (dict(color="C2", lw=3), "bet: right"), (dict(color="C7"), "bet: wrong")]:
    ax["net"].plot([], [], label=label, **style)
ax["net"].set_title(f"{BETS} bets by {SCORE}: {is_edge[bets].sum()} right")
ax["net"].legend(loc="lower right")
ax["net"].axis("off")
x, names = np.arange(len(results)), list(results)
ax["auc"].bar(x - 0.2, [results[m][0] for m in names], 0.38, color="C3", label="against all unlinked pairs (easy)")
ax["auc"].bar(x + 0.2, [results[m][1] for m in names], 0.38, color="C6", label="against nearby pairs (hard)")
ax["auc"].axhline(0.5, color="k", ls="--", lw=1)
ax["auc"].set_xticks(x, [m.replace(" ", "\n", 1) for m in names], fontsize=8)
ax["auc"].set(title="AUC (0.5 = guessing)", ylim=(0.2, 1.15))
ax["auc"].legend(loc="upper right", fontsize=7.5)
for name in names:
    ax["hits"].plot(np.arange(1, 41), hits[name], label=name)
ax["hits"].plot([0, 40], [0, 40 * guessing], "k--", lw=1, label="guessing")
ax["hits"].set(title="right bets", xlabel="bets placed")
ax["hits"].legend(fontsize=7.5)

print(f"{NETWORK}: {n} nodes, {is_edge.sum()} edges, {len(hidden)} hidden, average of {REPEATS} runs")
print(f"{'':<20}{'AUC easy':>10}{'AUC hard':>10}{f'right of {BETS}':>14}")
for name in names:
    print(f"{name:<20}{results[name][0]:>10.2f}{results[name][1]:>10.2f}{hits[name][BETS - 1]:>14.1f}")
print(f"{'guessing':<20}{0.5:>10.2f}{0.5:>10.2f}{BETS * guessing:>14.2f}")
plt.show()
