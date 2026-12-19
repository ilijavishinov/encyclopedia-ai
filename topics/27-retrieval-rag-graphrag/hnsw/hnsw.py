"""HNSW: graph-based vector search.

A complete small HNSW index: random levels, diverse links, greedy descent and
best-first search. Draws one search through the layers and recall against work.
"""
import heapq

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
M = 5                 # links per vector (twice as many on the bottom layer)
EF = 20               # search list size
DATA = "spread out"   # spread out, tight clusters
DIVERSE = True        # diversity rule when choosing links (False: simply the closest)
LAYERS = True         # upper layers (False: one flat graph)
K = 10
EF_BUILD = 40
SEED = 6


class HNSW:
    def __init__(self, X, diverse=DIVERSE, layers=LAYERS):
        self.X, self.diverse, self.entry, self.links = X, diverse, None, []   # links[layer][i] = neighbour ids
        u = np.random.default_rng(SEED + 1).random(len(X))
        self.level = np.minimum(3, (-np.log(1 - u) / np.log(M)).astype(int)) if layers else np.zeros(len(X), int)
        for i in range(len(X)):
            self.insert(i)

    def distances(self, q, ids):
        self.work += len(ids)
        return ((self.X[ids] - q) ** 2).sum(axis=1)

    def search_layer(self, q, start, ef, layer):
        """Best-first search. start and result are sorted lists of (distance, id)."""
        seen, todo, best = {i for _, i in start}, list(start), [(-d, i) for d, i in start]
        heapq.heapify(best)                                  # worst of the best on top
        while todo:
            d, i = heapq.heappop(todo)
            if len(best) >= ef and d > -best[0][0]:
                break                                        # nothing left can improve the list
            self.visited.append((layer, i))
            new = [j for j in self.links[layer][i] if j not in seen]
            seen.update(new)
            for dj, j in zip(self.distances(q, new), new):
                if len(best) < ef or dj < -best[0][0]:
                    heapq.heappush(todo, (dj, j))
                    heapq.heappush(best, (-dj, j))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, i) for d, i in best)

    def choose(self, candidates, m):
        if not self.diverse:
            return [i for _, i in candidates[:m]]
        keep = []                                            # skip i if a kept neighbour is closer to it than q is
        for d, i in candidates:
            if len(keep) < m and (not keep or self.distances(self.X[i], keep).min() > d):
                keep.append(i)
        return keep

    def descend(self, q, to_layer):
        self.work, self.visited = 0, []
        best = [(self.distances(q, [self.entry])[0], self.entry)]
        for layer in range(self.level[self.entry], to_layer, -1):
            best = self.search_layer(q, best[:1], 1, layer)
        return best

    def insert(self, i):
        q, top = self.X[i], self.level[i]
        while len(self.links) <= top:
            self.links.append({})
        for layer in range(top + 1):
            self.links[layer][i] = []
        if self.entry is None:
            self.entry = i
            return
        best = self.descend(q, top)
        for layer in range(min(top, self.level[self.entry]), -1, -1):
            best = self.search_layer(q, best, EF_BUILD, layer)
            limit = M if layer else 2 * M
            for j in self.choose(best, M):
                links = self.links[layer]
                links[i].append(j)
                links[j].append(i)
                if len(links[j]) > limit:                    # too many links: prune by the same rule
                    links[j] = self.choose(sorted(zip(self.distances(self.X[j], links[j]), links[j])), limit)
        if top > self.level[self.entry]:
            self.entry = i

    def search(self, q, k, ef):
        return [i for _, i in self.search_layer(q, self.descend(q, 0), max(ef, k), 0)[:k]]


# --- data: 350 points to look at, 1500 points in 16-D to measure ---------
rng = np.random.default_rng(SEED)
spread = DATA == "spread out"
towns = np.array([[.12, .2], [.35, .8], [.5, .25], [.68, .7], [.88, .2], [.92, .85], [.1, .65]])
flat2d = rng.random((350, 2)) if spread else np.clip(towns[np.arange(350) % 7] + rng.normal(0, 0.033, (350, 2)), 0, 1)
centres = rng.normal(size=(30, 16))
big = rng.normal(size=(1560, 16)) if spread else 3 * centres[rng.integers(0, 30, 1560)] + 0.35 * rng.normal(size=(1560, 16))
docs, queries = big[:1500], big[1500:]
truth = [set(np.argsort(((docs - q) ** 2).sum(1))[:K]) for q in queries]


def measure(index, ef):
    """Average distance computations and recall over all queries."""
    out = [(len(truth[n] & set(index.search(q, K, ef))) / K, index.work) for n, q in enumerate(queries)]
    recall, work = np.mean(out, axis=0)
    return work, recall


# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=[1.2, 1], layout="constrained")
g, query = HNSW(flat2d), np.array([0.83, 0.36])
found = g.search(query, K, EF)
tilt = lambda p, layer: (0.78 * p[..., 0] + 0.2 * p[..., 1], [0, 1.25, 1.75, 2.2][layer] + [1, .3, .27, .25][layer] * p[..., 1])
for layer, links in enumerate(g.links):
    left.fill(*tilt(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), layer), color="C0", alpha=0.06)
    for i, js in links.items():
        for j in js:
            left.plot(*tilt(flat2d[[i, j]], layer), color="0.7", lw=0.5, zorder=1)
    left.plot(*tilt(flat2d[list(links)], layer), ".", color="0.45", ms=3)
    path = [i for at, i in g.visited if at == layer]
    left.plot(*tilt(flat2d[path], layer), "o", color="C3", ms=4, label="expanded during the search" if layer == 0 else None)
    left.plot(*tilt(query, layer), "x", color="C7", ms=7, mew=2, label="query" if layer == 0 else None)
    left.text(1.0, [0, 1.25, 1.75, 2.2][layer], f"layer {layer}: {len(links)}", ha="right", fontsize=8)
left.plot(*tilt(flat2d[found], 0), "o", mfc="none", color="C2", ms=8, label=f"returned top {K}")
left.set(title=f"one search: {g.work} of {len(flat2d)} distances computed", xticks=[], yticks=[])
left.grid(False)
left.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3)

for name, color, options in [("full HNSW", "C0", (True, True)), ("no diversity rule", "C1", (False, True)),
                             ("no upper layers", "C2", (True, False))]:
    index = HNSW(docs, *options)
    curve = np.array([measure(index, ef) for ef in [10, 14, 20, 30, 45, 70, 100, 150]])
    right.plot(*curve.T, "o-", color=color, ms=4, label=name)
    print(f"{name:<20}recall@{K} from {curve[0, 1]:.1%} (ef = 10) to {curve[-1, 1]:.1%} (ef = 150)")
    if options == (DIVERSE, LAYERS):
        work, recall = measure(index, EF)
        right.plot(work, recall, "ko", mfc="none", ms=11, label=f"your setting, ef = {EF}")
        print(f"{'  at your ef':<20}recall@{K} {recall:.1%} with {work:.0f} of {len(docs)} distances")
right.set(xlabel="distance computations per query", ylabel=f"recall@{K}, 16 dimensions", ylim=(0, 1.04), xlim=(0, None))
right.legend(loc="lower right")
plt.show()
