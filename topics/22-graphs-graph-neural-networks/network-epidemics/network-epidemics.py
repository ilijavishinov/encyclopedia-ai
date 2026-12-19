"""Epidemics & influence on networks.

Spreads a disease (one contact can be enough) or a habit (a share of the friends is needed)
over four networks with equally many links, and compares ways of choosing the starters.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "with hubs"      # random, with hubs, neighbourhoods, four groups
RULE = "flu"               # "flu": passes along a link with chance P; "habit": needs a share P of the friends
P = 0.3                    # chance per link T, or needed share phi
START = "random"           # random, popular, greedy
STARTERS = 3               # 1 to 10
SEED = 1

N, BIG = 200, 3000         # nodes in the picture, nodes behind the curves
COLORS = {"random": "C0", "with hubs": "C6", "neighbourhoods": "C2", "four groups": "C3"}
rng = np.random.default_rng(SEED)


def make_links(kind, n):
    """Exactly 2n links, so every network has 4 links per node on average."""
    links, i = set(), np.arange(n)
    if kind == "neighbourhoods":                          # a ring where 2% of the links are shortcuts
        ring = np.r_[np.c_[i, (i + 1) % n], np.c_[i, (i + 2) % n]]
        links = {tuple(sorted(e)) for e in rng.permutation(ring)[: round(1.96 * n)].tolist()}
    if kind == "with hubs":                               # Pareto popularity, cut off at 30
        weight = (1 - (i + 0.5) / n * (1 - 30**-1.5)) ** (-1 / 1.5)
    elif kind == "four groups":                           # the first group gets almost half of the links
        weight = np.repeat([0.48, 0.2, 0.16, 0.16], n // 4)
    else:
        weight = np.ones(n)
    while len(links) < 2 * n:
        a, b = rng.choice(n, (2, n), p=weight / weight.sum())
        if kind == "four groups":                         # 96% of the links stay inside the group
            b = np.where(rng.random(n) < 0.96, a // (n // 4) * (n // 4) + rng.integers(n // 4, size=n),
                         rng.integers(n, size=n))
        for e in zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()):
            if e[0] != e[1] and len(links) < 2 * n:
                links.add(e)
    return np.array(sorted(links))


def clusters(links, n, T):
    """Keep every link with chance T. An outbreak reaches exactly the cluster of its starter."""
    a, b = links[rng.random(len(links)) < T].T
    label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1]
    return label, np.bincount(label)


def newman(degree, T):
    """Share reached by a large outbreak if the network is random with these degrees (Newman 2002)."""
    k, count = np.unique(degree, return_counts=True)
    p, u = count / count.sum(), 0.2
    for _ in range(300):
        u = 1 - T + T * np.sum(k * p * u ** np.maximum(k - 1.0, 0)) / np.sum(k * p)
    return 1 - np.sum(p * u**k)


def spread(A, starters, pass_on):
    """Round in which every node is reached (-1 = never)."""
    when = np.full(len(A), -1)
    when[starters] = 0
    for t in range(1, len(A)):
        if RULE == "flu":                                 # only the newest cases are infectious
            new = (pass_on[when == t - 1].any(0)) & (when < 0)
        else:
            new = (A[:, when >= 0].sum(1) >= P * A.sum(1) - 1e-9) & (when < 0) & (A.sum(1) > 0)
        if not new.any():
            break
        when[new] = t
    return when


# --- compute ------------------------------------------------------------
links = make_links(NETWORK, N)
A = np.zeros((N, N), bool)
A[links[:, 0], links[:, 1]] = A[links[:, 1], links[:, 0]] = True
degree = A.sum(1)

samples = [clusters(links, N, P) for _ in range(150)] if RULE == "flu" else None


def expected_reach(starters):
    if RULE == "habit":
        return np.mean(spread(A, starters, None) >= 0)
    return np.mean([size[np.unique(label[starters])].sum() for label, size in samples]) / N


def greedy(k_max=10):
    """Always add the person who brings the most additional people."""
    chosen = []
    for _ in range(k_max):
        if RULE == "habit":
            gain = [expected_reach(chosen + [v]) if v not in chosen else -1 for v in range(N)]
        else:                                             # size of v's cluster, if nobody covers it yet
            gain = sum(size[label] * ~np.isin(label, label[chosen]) for label, size in samples)
        chosen.append(int(np.argmax(gain)))
    return chosen


orders = {"random": rng.permutation(N)[:10], "popular": np.argsort(-degree, kind="stable")[:10], "greedy": greedy()}
reach = {name: [expected_reach(np.array(order[:k])) for k in range(1, 11)] for name, order in orders.items()}
coin = np.zeros((N, N), bool)
coin[links[:, 0], links[:, 1]] = rng.random(len(links)) < P
when = spread(A, np.array(orders[START][:STARTERS]), coin | coin.T)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["net", "net", "net"], ["time", "size", "start"]], figsize=(10, 8),
                             height_ratios=[1.6, 1], layout="constrained")
X = np.random.default_rng(3).normal(size=(N, 2))          # force layout, for the picture only
if NETWORK == "neighbourhoods":
    X = np.c_[np.cos(np.arange(N) * 2 * np.pi / N), np.sin(np.arange(N) * 2 * np.pi / N)]
else:
    for t in range(200):
        d = X[:, None] - X[None]
        r2 = (d**2).sum(-1) + 1e-5
        force = (d * (0.0085 / r2 - 5.4 * A * np.sqrt(r2))[..., None]).sum(1) - 0.7 * X
        length = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
        X += force / length * np.minimum(length, 0.1 * (1 - t / 200) + 0.002)
reached = when >= 0
for i, j in links:
    ax["net"].plot(*X[[i, j]].T, color="C0" if reached[i] and reached[j] else "0.8", lw=0.7, zorder=1)
dots = ax["net"].scatter(*X.T, s=15 + 8 * degree, c=np.where(reached, when, np.nan), cmap="viridis_r",
                         edgecolor="0.5", lw=0.6, plotnonfinite=True, zorder=2)
dots.cmap.set_bad("white")
ax["net"].scatter(*X[when == 0].T, s=170, facecolor="none", edgecolor="k", lw=1.6, zorder=3)
fig.colorbar(dots, ax=ax["net"], label="round in which it was reached", shrink=0.7)
ax["net"].set_title(f"{NETWORK}: {reached.sum()} of {N} reached (white: never; ringed: starters)")
ax["net"].axis("off")
ax["time"].bar(range(when.max() + 1), np.bincount(when[reached]))
ax["time"].set(title="new cases per round", xlabel="round")

grid = np.linspace(0, 1, 26)
for kind, color in COLORS.items():
    if RULE == "flu":
        big = make_links(kind, BIG)
        d = np.bincount(big.ravel(), minlength=BIG)
        ax["size"].plot(grid, [clusters(big, BIG, T)[1].max() / BIG for T in grid], ".", color=color, label=kind)
        if kind in ("random", "with hubs"):
            ax["size"].plot(grid, [newman(d, T) for T in grid], color=color, lw=1.2)
ax["size"].axvline(P, color="k", ls=":")
if RULE == "flu":
    ax["size"].set(title="large outbreak (lines: theory)", xlabel="chance per link T", ylabel="share reached")
    ax["size"].legend(loc="lower right", fontsize=7.5)
else:
    ax["size"].hist(1 / np.maximum(degree, 1), bins=np.linspace(0, 1, 21))
    ax["size"].set(title="share that one friend makes up", xlabel="1 / number of friends", ylabel="people")
for (name, y), color in zip(reach.items(), ["C3", "C7", "C0"]):
    ax["start"].plot(range(1, 11), y, ".-", color=color, label=name)
ax["start"].plot(STARTERS, reach[START][STARTERS - 1], "ko", ms=10, fillstyle="none")
ax["start"].set(title="expected share reached", xlabel="number of starters", ylim=(0, None))
ax["start"].legend()

excess = (np.mean(degree**2) - degree.mean()) / degree.mean()
print(f"network           {NETWORK}: {N} nodes, {len(links)} links, most links of one node {degree.max()}")
if RULE == "flu":
    print(f"new cases per case {P * excess:.2f}, threshold T = {1 / excess:.2f} (if wired at random)")
print(f"this run          {reached.mean():.1%} reached in {when.max()} rounds")
for name, y in reach.items():
    print(f"start {name:<11} 1 starter {y[0]:.0%}, 5 starters {y[4]:.0%}, 10 starters {y[9]:.0%}")
plt.show()
