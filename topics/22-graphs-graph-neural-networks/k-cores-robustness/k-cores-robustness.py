"""k-cores & network robustness.

Peels networks down to their cores and removes nodes at random or on purpose,
to see when the network falls apart and when its core collapses.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "hubs"        # hubs (heavy-tailed degrees), equal (Erdős–Rényi), karate (real)
REMOVAL = "most links"  # random, most links, recounted (most links, counted again each time), deepest core
K = 3                   # core to follow
REMOVED = 0.02          # share of nodes removed in the bar chart
AVERAGE_DEGREE = 4
NODES = 3000
SEED = 1

KARATE = """1-0 2-0 2-1 3-0 3-1 3-2 4-0 5-0 6-0 6-4 6-5 7-0 7-1 7-2 7-3 8-0 8-2 9-2 10-0 10-4 10-5 11-0 12-0
12-3 13-0 13-1 13-2 13-3 16-5 16-6 17-0 17-1 19-0 19-1 21-0 21-1 25-23 25-24 27-2 27-23 27-24 28-2 29-23
29-26 30-1 30-8 31-0 31-24 31-25 31-28 32-2 32-8 32-14 32-15 32-18 32-20 32-22 32-23 32-29 32-30 32-31
33-8 33-9 33-13 33-14 33-15 33-18 33-19 33-20 33-22 33-23 33-26 33-27 33-28 33-29 33-30 33-31 33-32"""
rng = np.random.default_rng(SEED)


def make_network():
    """Neighbour lists. Both ends of a link are drawn in proportion to a node's popularity."""
    if NETWORK == "karate":
        links = {tuple(map(int, e.split("-"))) for e in KARATE.split()}
    else:
        u = (np.arange(NODES) + rng.random(NODES)) / NODES
        w = (1 - u * (1 - 80**-1.3)) ** (-1 / 1.3) if NETWORK == "hubs" else np.ones(NODES)
        links = set()
        while len(links) < round(AVERAGE_DEGREE * NODES / 2):
            a, b = sorted(rng.choice(NODES, 2, p=w / w.sum()).tolist()) if NETWORK == "hubs" else \
                sorted(rng.integers(NODES, size=2).tolist())
            if a != b:
                links.add((a, b))
    neighbours = [[] for _ in range(34 if NETWORK == "karate" else NODES)]
    for a, b in links:
        neighbours[a].append(b), neighbours[b].append(a)
    return neighbours


def core_numbers(neighbours, alive):
    """Keep taking away a node with the fewest links left; its core number is the highest minimum seen."""
    links = [sum(alive[w] for w in nb) if alive[v] else -1 for v, nb in enumerate(neighbours)]
    core, waiting, k = np.full(len(links), -1), [[] for _ in range(max(links) + 1)], 0
    for v, d in enumerate(links):
        if d >= 0:
            waiting[d].append(v)
    for d, bucket in enumerate(waiting):
        for v in bucket:                          # the bucket can grow while we empty it
            if core[v] >= 0 or links[v] != d:
                continue
            k = max(k, d)
            core[v] = k
            for w in neighbours[v]:
                if alive[w] and core[w] < 0 and links[w] > d:
                    links[w] -= 1
                    waiting[links[w]].append(w)
    return core


def removal_order(neighbours, how):
    n, tie = len(neighbours), rng.random(len(neighbours))
    degree = np.array([len(nb) for nb in neighbours])
    if how == "random":
        return np.argsort(tie)
    if how == "most links":
        return np.lexsort((tie, -degree))
    if how == "deepest core":
        return np.lexsort((tie, -degree, -core_numbers(neighbours, np.ones(n, bool))))
    order = []                                    # recounted: look again after every removal
    for _ in range(n):
        v = int(np.argmax(degree + tie / 2))
        order.append(v)
        degree[v] = -n
        degree[neighbours[v]] -= 1
    return np.array(order)


def largest_piece(neighbours, order):
    """Put the nodes back in reverse order and merge pieces (union-find): the whole curve in one pass."""
    n = len(order)
    parent, size, present, curve, best = list(range(n)), [1] * n, [False] * n, np.zeros(n + 1), 1

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for removed in range(n - 1, -1, -1):
        v = int(order[removed])
        present[v] = True
        for w in neighbours[v]:
            if present[w]:
                a, b = root(v), root(w)
                if a != b:
                    parent[b] = a
                    size[a] += size[b]
                    best = max(best, size[a])
        curve[removed] = best / n
    return curve


def core_sizes(neighbours, order, share):
    """Share of nodes in the 1-core, 2-core, ... 8-core after removing the first nodes of the order."""
    alive = np.ones(len(order), bool)
    alive[order[:round(share * len(order))]] = False
    core = core_numbers(neighbours, alive)
    return np.array([(core >= k).mean() for k in range(1, 9)])


# --- compute ------------------------------------------------------------
net = make_network()
n = len(net)
attack = "most links" if REMOVAL == "random" else REMOVAL
pieces = {how: largest_piece(net, removal_order(net, how)) for how in ["random", attack]}
order = removal_order(net, REMOVAL)
shares = np.arange(0, 0.91, 0.02)
cores = np.array([core_sizes(net, order, f) for f in shares])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1.6, 1], layout="constrained")
x = np.arange(n + 1) / n
left.plot(x, pieces["random"], color="C0", label="largest piece, random failures")
left.plot(x, pieces[attack], color="C7", label=f"largest piece, {attack} first")
left.plot(shares, cores[:, K - 1], color="C2", label=f"{K}-core, removal: {REMOVAL}")
left.set(xlabel="share of nodes removed", ylabel="share of all nodes", xlim=(0, 0.9), title=f"{NETWORK}, {n} nodes")
left.legend()
right.bar(range(1, 9), cores[0], 0.75, color="0.8", label="complete network")
right.bar(range(1, 9), core_sizes(net, order, REMOVED), 0.5, color="C2", label=f"after removing {REMOVED:.0%}")
right.set(xlabel="core k", title="share of nodes in the k-core")
right.legend()

degree = np.array([len(nb) for nb in net])
kappa = (degree**2).mean() / degree.mean()
for how, curve in pieces.items():
    print(f"{how + ':':<14} largest piece falls below 5% when {np.argmax(curve <= 0.05) / n:.0%} of the nodes are gone")
print(f"theory:        random failures end the giant piece at f_c = {1 - 1 / (kappa - 1):.0%}")
gone = shares[np.argmax(cores[:, K - 1] < 0.005)]
print(f"{K}-core:        {cores[0, K - 1]:.0%} of the nodes at the start, gone at {gone:.0%} removed ({REMOVAL})")
plt.show()
