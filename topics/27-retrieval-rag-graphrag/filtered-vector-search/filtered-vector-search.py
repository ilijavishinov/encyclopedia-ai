"""Filtered vector search: post-filtering, pre-filtering and in-graph filtering compared.

Builds a small navigable small-world graph over 2-D points, then searches for the 10 nearest
points that pass a filter, with four strategies, and measures recall and distance computations.
"""
import heapq

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SELECTIVITY = 0.1       # share of points that pass the filter (upper plot): 0.01 ... 1
METHOD = "two"          # upper plot: post, pre, sub (passing nodes only), two (two-hop, ACORN-style)
WHICH_PASS = "random"   # random (coin flip) or away (right-most points pass, queries come from the left)
OVERFETCH = 3           # post-filter fetches k * OVERFETCH neighbours, then filters
EF = 40                 # beam width of the graph search
SEED = 5

N, M, K, N_QUERIES = 3000, 8, 10, 40
SELS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]
NAMES = {"post": "post-filter", "pre": "pre-filter (brute force)", "sub": "in-graph, passing nodes only",
         "two": "in-graph + two-hop (ACORN-style)"}

# --- simulated vectors: 14 clusters in 2-D --------------------------------
rng = np.random.default_rng(SEED)
centres = np.column_stack([0.1 + 0.8 * rng.random((14, 2)), 0.025 + 0.05 * rng.random(14)])
c = centres[rng.integers(0, 14, N)]
P = c[:, :2] + rng.normal(size=(N, 2)) * c[:, 2:]
u_random = rng.random(N)
u_away = np.empty(N)
u_away[np.argsort(-P[:, 0])] = (np.arange(N) + 0.5) / N          # right-most points get the smallest values
U = u_away if WHICH_PASS == "away" else u_random

# --- NSW graph: insert in random order, link each point both ways to its M nearest earlier points --
order = rng.permutation(N)
adj = [set() for _ in range(N)]
for t in range(1, N):
    i, earlier = order[t], order[:t]
    d = ((P[earlier] - P[i]) ** 2).sum(1)
    for j in earlier[np.argsort(d)[:M]]:
        adj[i].add(j)
        adj[j].add(i)
entry = int(np.argmin(((P - 0.5) ** 2).sum(1)))

source = np.flatnonzero(u_away > 0.5) if WHICH_PASS == "away" else np.arange(N)
queries = P[rng.choice(source, N_QUERIES)] + rng.normal(0, 0.02, (N_QUERIES, 2))


def graph_search(q, ef, ok, how):
    """Best-first search with a beam of width ef. how: all nodes / sub (passing only) / two (two-hop)."""
    start = entry if how == "all" else next((i for i in order if ok[i]), None)
    if start is None:
        return [], 0, []
    seen, visited = {start}, [start]
    d0 = ((P[start] - q) ** 2).sum()
    cand, best = [(d0, start)], [(-d0, start)]            # min-heap of the frontier, max-heap of the beam
    while cand:
        dc, c = heapq.heappop(cand)
        if len(best) >= ef and dc > -best[0][0]:
            break
        nbrs = []
        for n in adj[c]:
            if n in seen:
                continue
            if how == "all" or ok[n]:
                seen.add(n)
                nbrs.append(n)
            elif how == "two":                              # hop over a failing node to its passing neighbours
                for m in adj[n]:
                    if m not in seen and ok[m]:
                        seen.add(m)
                        nbrs.append(m)
        for n in nbrs:
            visited.append(n)
            d = ((P[n] - q) ** 2).sum()
            if len(best) < ef or d < -best[0][0]:
                heapq.heappush(cand, (d, n))
                heapq.heappush(best, (-d, n))
                if len(best) > ef:
                    heapq.heappop(best)
    return [i for _, i in sorted((-d, i) for d, i in best)], len(visited), visited


def run(method, q, s):
    ok = U < s
    if method == "pre":                                     # distance to every passing point, exact
        idx = np.flatnonzero(ok)
        d = ((P[idx] - q) ** 2).sum(1)
        return list(idx[np.argsort(d)[:K]]), len(idx), list(idx)
    if method == "post":
        kk = K * OVERFETCH
        ids, nd, vis = graph_search(q, max(EF, kk), ok, "all")
        return [i for i in ids[:kk] if ok[i]][:K], nd, vis
    ids, nd, vis = graph_search(q, max(EF, K), ok, method)
    return ids[:K], nd, vis


# --- compute: recall@10 and distance computations for every strategy and selectivity --------
table = {m: [] for m in NAMES}
for s in SELS:
    truths = [set(run("pre", q, s)[0]) for q in queries]
    for m in NAMES:
        res = [run(m, q, s) for q in queries]
        rec = np.mean([len(t & set(r[0])) / max(1, len(t)) for r, t in zip(res, truths)])
        table[m].append((rec, np.mean([r[1] for r in res]), np.mean([len(r[0]) for r in res])))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "rec"], ["map", "cost"]], figsize=(12, 6), layout="constrained")
ok = U < SELECTIVITY
q = queries[0]
ids, nd, vis = run(METHOD, q, SELECTIVITY)
a = ax["map"]
a.plot(*P[~ok].T, ".", color="0.6", ms=2, label="fails the filter")
a.plot(*P[ok].T, ".", color="C0", ms=4, label="passes")
a.plot(*P[vis].T, ".", color="C3", ms=4, label="distance computed")
t = run("pre", q, SELECTIVITY)[0]
a.plot(*P[t].T, "o", mfc="none", color="k", ms=10, label="true 10 nearest passing")
a.plot(*P[ids].T, "o", color="C2", ms=6, label="returned")
a.plot(*q, "x", color="C7", ms=12, mew=3, label="query")
a.set(xlabel="dimension 1", ylabel="dimension 2", title=f"{NAMES[METHOD]}, selectivity {SELECTIVITY:.0%}")
a.legend(loc="lower left", fontsize=8)
for m, col in zip(NAMES, ["C1", "C6", "C0", "C2"]):
    r = np.array(table[m])
    ax["rec"].plot(SELS, r[:, 0], "o-", color=col, label=NAMES[m])
    ax["cost"].plot(SELS, r[:, 1], "o-", color=col)
ax["rec"].set(xscale="log", ylabel="recall@10", ylim=(0, 1.05))
ax["rec"].legend(fontsize=8)
ax["cost"].set(xscale="log", yscale="log", xlabel="selectivity", ylabel="distances per query")
for b in (ax["rec"], ax["cost"]):
    b.axvline(SELECTIVITY, color="0.6", ls="--")

print(f"average links per node: {np.mean([len(x) for x in adj]):.1f}")
print("selectivity " + "".join(f"{s:>9.0%}" for s in SELS))
for m in NAMES:
    print(f"{m:<5} recall " + "".join(f"{r[0]:>9.2f}" for r in table[m]))
    print(f"{m:<5} dists  " + "".join(f"{r[1]:>9.0f}" for r in table[m]))
plt.show()
