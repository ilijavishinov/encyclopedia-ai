"""Leiden algorithm: communities that never fall into pieces.

Runs Louvain and Leiden on the same toy knowledge graph, counts communities that
consist of separate pieces, and splits large communities again to get a hierarchy.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GAMMA = 0.056      # resolution: higher values give smaller, denser communities
RUNS = 2           # runs shown in the pictures, each starts from the last result
MAX_SIZE = 12      # larger communities are split again (hierarchy)
SEED = 12
ORDERS = 10        # node orders averaged in the two line plots
THETA = 0.01       # randomness of the refinement

rng = np.random.default_rng(SEED)


def make_world():
    """4 subjects of 4 topics each, plus bridges that tie two small side topics to a subject."""
    links, bridges, home, n = set(), [], [], 0

    def team(size, p, where):
        nonlocal n
        nodes = list(range(n, n + size))
        n += size
        home.extend([where] * size)
        for i, v in enumerate(nodes[1:], 1):
            links.add((nodes[rng.integers(i)], v))                  # a random tree keeps the team connected
            links.update((u, v) for u in nodes[:i] if rng.random() < p)
        return nodes
    main = []
    for t in range(4):
        where = np.array([2 * (t % 2) - 1, 2 * (t // 2) - 1])
        topics = [team(rng.integers(5, 7), 0.5, where) for _ in range(4)]
        links.update((rng.choice(topics[j]), rng.choice(topics[i])) for i in range(4) for j in range(i) for _ in "12")
        main.append(np.concatenate(topics))
        for _ in range(2):
            bridge, = team(1, 0, where)
            bridges.append(bridge)
            links.update((bridge, team(rng.integers(3, 5), 0.6, 2 * where)[0]) for _ in "12")
            links.update((rng.choice(topic), bridge) for topic in topics)
    links.update((rng.choice(main[j]), rng.choice(main[i])) for i in range(4) for j in range(i))
    return n, sorted((int(a), int(b)) for a, b in links), bridges, np.array(home)


def graph(n, links):
    """Neighbour dictionaries with link weights, and the number of original nodes in every node."""
    nb = [{} for _ in range(n)]
    for a, b in links:
        nb[a][b] = nb[b][a] = 1
    return nb, [1] * n


def links_into(nb_i, label):
    """Total link weight from one node into every group."""
    out = {}
    for j, w in nb_i.items():
        out[label[j]] = out.get(label[j], 0) + w
    return out


def move_phase(nb, size, c, gamma):
    """Every node joins the neighbouring community with the best gain: links - gamma * pairs."""
    total = np.bincount(c, size, minlength=2 * len(c)).tolist()     # spare labels for new communities
    queue, waiting, i = rng.permutation(len(c)).tolist(), set(range(len(c))), 0
    while i < len(queue):
        v, i = queue[i], i + 1
        waiting.discard(v)
        total[c[v]] -= size[v]
        into = links_into(nb[v], c)
        gain = {x: w - gamma * size[v] * total[x] for x, w in {c[v]: 0, **into}.items()}
        best = max(gain, key=gain.get)
        if gain[best] <= gain[c[v]] + 1e-12:
            best = c[v]
        if gain[best] < -1e-12:
            best = next(x for x, s in enumerate(total) if s == 0)   # better off alone
        total[best] += size[v]
        if best != c[v]:
            c[v] = best
            again = [j for j in nb[v] if c[j] != best and j not in waiting]
            queue += again                                          # only their situation has changed
            waiting.update(again)


def refine_phase(nb, size, c, gamma):
    """Rebuild every community from single nodes, merging only parts that are well connected."""
    r, s, total = list(range(len(c))), list(size), np.bincount(c, size)
    cut = [links_into(nb[v], c).get(c[v], 0) for v in range(len(c))]  # links to the rest of the community
    alone = [True] * len(c)
    well_connected = lambda x, whole: cut[x] >= gamma * s[x] * (whole - s[x]) - 1e-12
    for v in rng.permutation(len(c)).tolist():
        if not alone[v] or not well_connected(v, total[c[v]]):
            continue
        into = links_into({j: w for j, w in nb[v].items() if c[j] == c[v]}, r)
        options = [(0, v)] + [(w - gamma * size[v] * s[x], x) for x, w in into.items()
                              if w >= gamma * size[v] * s[x] and well_connected(x, total[c[v]])]
        gain = np.array([g for g, _ in options])
        p = np.exp((gain - gain.max()) / THETA)
        x = options[rng.choice(len(options), p=p / p.sum())][1]
        if x != v:
            r[v], alone[x], alone[v] = x, False, False
            cut[x] += cut[v] - 2 * into[x]
            s[x] += size[v]
    return r


def detect(nb, size, gamma, leiden, start=None):
    """One run: move, (refine,) aggregate, until nothing merges any more."""
    member = np.arange(len(nb))                                     # super-node of every original node
    c = list(range(len(nb))) if start is None else list(start)
    while True:
        move_phase(nb, size, c, gamma)
        part = refine_phase(nb, size, c, gamma) if leiden else c
        names, part = np.unique(part, return_inverse=True)
        if len(names) == len(nb):
            return np.unique(np.array(c)[member], return_inverse=True)[1]
        new_nb, community = [{} for _ in names], np.zeros(len(names), int)
        for v, a in enumerate(part):
            community[a] = c[v]                                     # super-nodes start in their old community
            for b, w in links_into(nb[v], part).items():
                if a != b:
                    new_nb[a][b] = new_nb[a].get(b, 0) + w
        nb, size, member = new_nb, np.bincount(part, size).tolist(), part[member]
        c = np.unique(community, return_inverse=True)[1].tolist()


def repeated(leiden, runs):
    results, c = [], None
    for _ in range(runs):
        c = detect(*G, GAMMA, leiden, c)
        results.append(c)
    return results


def pieces(nodes):
    left, count = set(nodes), 0
    while left:
        stack, count = [left.pop()], count + 1
        while stack:
            found = left & G[0][stack.pop()].keys()
            left -= found
            stack += found
    return count


def quality(c):
    sizes = np.bincount(c)
    return sum(c[a] == c[b] for a, b in LINKS) - GAMMA * np.sum(sizes * (sizes - 1) / 2)


def split(nodes, gamma, level, x):
    """Cluster a large community again on its own, with a higher resolution."""
    blocks.append((level, x, nodes))
    while len(nodes) > MAX_SIZE and gamma < 1:
        gamma *= 2
        index = {v: i for i, v in enumerate(nodes)}
        c = detect(*graph(len(nodes), [(index[a], index[b]) for a, b in LINKS if a in index and b in index]), gamma, True)
        if c.max() > 0:
            for k in np.argsort(-np.bincount(c), kind="stable"):
                part = [v for v, label in zip(nodes, c) if label == k]
                split(part, gamma, level + 1, x)
                x += len(part)
            return


# --- compute ------------------------------------------------------------
N, LINKS, BRIDGES, HOME = make_world()
G = graph(N, LINKS)
members = lambda c: [np.flatnonzero(c == k).tolist() for k in range(c.max() + 1)]
broken = lambda c: [m for m in members(c) if pieces(m) > 1]
stats = {name: np.mean([[(len(broken(c)) / (c.max() + 1), quality(c) / len(LINKS)) for c in repeated(leiden, 4)]
                        for _ in range(ORDERS)], 0) for name, leiden in [("Louvain", False), ("Leiden", True)]}
shown = {"Louvain": repeated(False, RUNS)[-1], "Leiden": repeated(True, RUNS)[-1]}
blocks = []                                                         # (level, position, nodes) of every community
for m in members(shown["Leiden"]):
    split(m, GAMMA, 0, sum(len(b) for level, _, b in blocks if level == 0))
levels = [level for level, _, _ in blocks]

X = HOME + rng.normal(0, 0.1, (N, 2))                               # spring layout, for the pictures only
A = np.zeros((N, N))
A[tuple(np.array(LINKS).T)] = A[tuple(np.array(LINKS)[:, ::-1].T)] = 1
for t in range(250):
    d = X[:, None] - X[None]
    r2 = (d**2).sum(-1) + 1e-5
    force = (d * (0.015 / r2 - A * np.sqrt(r2) / 0.12)[..., None]).sum(1) - 0.25 * X
    length = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
    X += force / length * np.minimum(length, 0.06 * (1 - t / 250) + 0.002)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9.5, 8.5), layout="constrained")
ax = fig.subplot_mosaic([["Louvain"] * 3 + ["Leiden"] * 3, ["pieces"] * 2 + ["quality"] * 2 + ["tree"] * 2],
                        height_ratios=[1.6, 1])
palette = np.array([plt.cm.tab20(i / 20) for i in range(20)])
for name, c in shown.items():
    for a, b in LINKS:
        ax[name].plot(*X[[a, b]].T, color=palette[c[a] % 20] if c[a] == c[b] else "0.75", lw=1, zorder=1)
    ax[name].scatter(*X.T, s=np.where(np.isin(np.arange(N), BRIDGES), 70, 25), c=palette[c % 20], zorder=2)
    bad = sum(broken(c), [])
    ax[name].scatter(*X[bad].T, s=90, facecolor="none", edgecolor="k", zorder=3)
    ax[name].set_title(f"{name}, {RUNS} run(s): {c.max() + 1} communities,\n{len(broken(c))} in separate pieces (ringed)")
    ax[name].axis("off")
for k, (key, title) in enumerate([("pieces", "share of communities in pieces"), ("quality", "quality per link")]):
    for name, color in [("Louvain", "C1"), ("Leiden", "C0")]:
        ax[key].plot(range(1, 5), stats[name][:, k], "o-", color=color, label=name)
    ax[key].set(title=title, xlabel="runs", xticks=range(1, 5))
ax["pieces"].yaxis.set_major_formatter("{x:.0%}")
ax["pieces"].legend()
for level, x, m in blocks:
    ax["tree"].barh(level, len(m), left=x, color=palette[shown["Leiden"][m[0]] % 20], edgecolor="white")
ax["tree"].set(title=f"hierarchy: split if larger than {MAX_SIZE}", xlabel="nodes", ylabel="level",
               yticks=range(max(levels) + 1), ylim=(max(levels) + 0.6, -0.6))
ax["tree"].grid(False)

print(f"network           {N} nodes, {len(LINKS)} links, {len(BRIDGES)} bridges; gamma = {GAMMA}")
for name, c in shown.items():
    print(f"{name:<17} {c.max() + 1} communities, {len(broken(c))} in pieces, quality {quality(c):.1f}")
for name, s in stats.items():
    print(f"{name:<17} in pieces after 1, 2, 3, 4 runs: " + ", ".join(f"{v:.0%}" for v in s[:, 0]))
print("hierarchy         " + " -> ".join(str(levels.count(k)) for k in range(max(levels) + 1)) + " communities per level")
plt.show()
