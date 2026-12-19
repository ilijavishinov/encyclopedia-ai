"""Hierarchical retrieval & RAPTOR: search a tree of summaries.

Builds a summary tree over 64 simulated chunk vectors by repeated clustering, then
compares searching the leaves only, walking down the tree, and the collapsed tree.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LEVEL = 2            # the drawn question is about: 0 one detail, 1 a section, 2 a chapter, 3 the whole text
SEARCH = "collapsed" # leaves, traversal, collapsed
K = 4                # nodes given to the LLM
CLUSTER = 4          # chunks per cluster
SUMMARY_ERROR = 0.4
SEED = 3
DIM, DETAIL_KEPT = 48, 0.3   # a summary keeps 30% of the detail of the level below

LEVELS = ["one detail", "a section", "a chapter", "the whole text"]
rng = np.random.default_rng(SEED)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# --- the document: 4 chapters x 4 sections x 4 chunks ----------------------
leaf = np.arange(64)
chapter, section, detail = (unit(rng.normal(size=(n, DIM))) for n in (4, 16, 64))
chunks = unit(0.45 * chapter[leaf // 16] + 0.60 * section[leaf // 4] + 0.75 * detail)


def question(level):
    """One question per chunk at this level of breadth, plus some noise in the wording."""
    core = [0.50 * section[leaf // 4] + 0.85 * detail,
            0.40 * chapter[leaf // 16] + 0.90 * section[leaf // 4],
            chapter[leaf // 16],
            np.tile(chapter.sum(0), (64, 1))][level]
    return unit(unit(core) + 0.4 * unit(rng.normal(size=(64, DIM))))


def kmeans(X, k):
    """Cosine k-means, started from points that are far apart."""
    first = [rng.integers(len(X))]
    while len(first) < k:
        first.append(np.argmin((X @ X[first].T).max(1)))
    centres = X[first]
    for _ in range(12):
        label = np.argmax(X @ centres.T, 1)
        centres = np.array([unit(X[label == j].sum(0)) if (label == j).any() else centres[j]
                            for j in range(k)])
    return label


def build_tree(X):
    """Every node: vector, height, the leaves below it, its children."""
    nodes = [dict(vec=x, height=0, leaves=[i], kids=[]) for i, x in enumerate(X)]
    layers = [list(range(len(X)))]
    while len(layers[-1]) > max(2, CLUSTER):
        layer = np.array(layers[-1])
        label = kmeans(np.array([nodes[i]["vec"] for i in layer]), max(1, round(len(layer) / CLUSTER)))
        new = []
        for j in np.unique(label):
            kids = layer[label == j].tolist()
            mean = unit(sum(nodes[i]["vec"] for i in kids))      # shared theme stays, details cancel
            vec = unit(mean + SUMMARY_ERROR * unit(rng.normal(size=DIM)))
            new.append(len(nodes))
            below = sum((nodes[i]["leaves"] for i in kids), [])
            nodes.append(dict(vec=vec, height=len(layers), kids=kids, leaves=below))
        layers.append(new)
    return nodes, layers


def search(q, method):
    similarity = vectors @ q

    def best(candidates, n):
        return sorted(candidates, key=lambda i: -similarity[i])[:n]
    if method == "leaves":
        return best(layers[0], K)
    if method == "collapsed":
        return best(range(len(nodes)), K)
    chosen, candidates, depth = [], layers[-1], len(layers)      # traversal: K is shared between the levels
    for d in range(depth):
        share = min(K - len(chosen), max(1, K * (d + 1) // depth - K * d // depth))
        picked = best(candidates, share)
        chosen += picked
        candidates = [kid for i in picked for kid in nodes[i]["kids"]]
    return chosen


def coverage(chosen, level):
    """How well each chunk is represented: 1 at the question's level, less if detail was lost."""
    c = np.zeros(64)
    for i in chosen:
        below = nodes[i]["leaves"]
        c[below] = np.maximum(c[below], DETAIL_KEPT ** max(0, nodes[i]["height"] - level))
    return c


def relevant(level, i):
    size = 4**level
    return np.arange(i // size * size, i // size * size + size)


# --- compute ------------------------------------------------------------
nodes, layers = build_tree(chunks)
vectors = np.array([n["vec"] for n in nodes])
questions = [question(level) for level in range(4)]
METHODS = {"leaves": "C3", "traversal": "C2", "collapsed": "C0"}
answered = {m: [np.mean([coverage(search(questions[a][i], m), a)[relevant(a, i)].mean() for i in leaf])
                for a in range(4)] for m in METHODS}

# --- draw ---------------------------------------------------------------
fig, (ax, low) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.5, 1], layout="constrained")
asked = 21
q, position = questions[LEVEL][asked], {}


def place(i):      # x position: leaves from left to right, every summary above the middle of its children
    for kid in nodes[i]["kids"]:
        place(kid)
    inner = [position[kid] for kid in nodes[i]["kids"]]
    position[i] = np.mean(inner) if inner else sum(not nodes[j]["kids"] for j in position)


for root in layers[-1]:
    place(root)
for i, node in enumerate(nodes):
    for kid in node["kids"]:
        ax.plot([position[i], position[kid]], [node["height"], nodes[kid]["height"]], "0.6", lw=0.5, zorder=1)
chosen = search(q, SEARCH)
xy = np.array([(position[i], nodes[i]["height"]) for i in range(len(nodes))])
size = np.where(xy[:, 1] > 0, 130, 40)
ax.scatter(*xy.T, s=size, c=vectors @ q, vmin=0, edgecolor="0.6", lw=0.5, zorder=2)
ax.scatter(*xy[chosen].T, s=size[chosen] * 1.6, facecolor="none", edgecolor="C1", lw=2.5, zorder=3,
           label="given to the LLM")
wanted = relevant(LEVEL, asked)
ax.scatter([position[i] for i in wanted], np.full(len(wanted), -0.25), marker="s", s=26, color="C6",
           label="relevant chunks")
ax.set(title=f"question about {LEVELS[LEVEL]}, search: {SEARCH} (darker = more similar)",
       xticks=[], yticks=range(len(layers)), ylabel="level")
ax.legend(loc="center right", bbox_to_anchor=(1, 0.8), frameon=True)
ax.grid(False)
for j, (m, color) in enumerate(METHODS.items()):
    bars = low.bar(np.arange(4) + 0.27 * (j - 1), answered[m], 0.25, color=color, label=m)
    low.bar_label(bars, fmt=lambda v: f"{v:.0%}", fontsize=8)
low.set(xticks=range(4), xticklabels=LEVELS, ylim=(0, 1.1), ylabel="question answered",
        title=f"average over 64 questions of each kind, {K} nodes")
low.legend()

print(f"tree: {' -> '.join(str(len(x)) for x in layers)} nodes, {len(nodes) - 64} summaries written")
print(f"question answered  " + "".join(f"{s:>16}" for s in LEVELS))
for m, row in answered.items():
    print(f"{m:<19}" + "".join(f"{v:>16.0%}" for v in row))
plt.show()
