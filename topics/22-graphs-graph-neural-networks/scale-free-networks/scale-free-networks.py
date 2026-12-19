"""Scale-free networks & preferential attachment.

Grows a network in which newcomers prefer nodes that already have many links,
and compares the numbers of links with the exact power law for beta = 1.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BETA = 1.0              # preference: 0 = none, 1 = proportional to the links, above 1 = stronger
M = 2                   # links per newcomer
NODES = 10_000
ATTRACTIVENESS = False  # True: nodes differ in how attractive they are in themselves
SEED = 2
SHOWN = 150             # nodes in the picture

rng = np.random.default_rng(SEED)


def grow(n, m, beta, differ):
    """Each newcomer links to m nodes chosen with probability ~ attractiveness * degree^beta.

    Trick: picking a random link END picks a node in proportion to its degree.
    Accepting that node only sometimes turns degree into degree^beta."""
    ends, degree, links = [], np.zeros(n, int), []
    appeal = rng.uniform(0.02, 1, n) if differ else np.ones(n)

    def link(a, b):
        ends.extend((a, b))
        links.append((a, b))
        degree[a] += 1
        degree[b] += 1
    for i in range(m + 1):              # start: m + 1 nodes, all linked to each other
        for j in range(i):
            link(i, j)
    biggest = m
    for i in range(m + 1, n):
        chosen = set()
        while len(chosen) < m:
            v = ends[int(rng.random() * len(ends))]
            accept = (degree[v] / biggest) ** (beta - 1) if beta >= 1 else (m / degree[v]) ** (1 - beta)
            if v not in chosen and rng.random() < accept * appeal[v]:
                chosen.add(v)
        for v in chosen:
            link(i, v)
            biggest = max(biggest, degree[v])
    return degree, np.array(links)


def spring_layout(n, links, steps=200, seed=4):
    k, X = 1.1 / np.sqrt(n), np.random.default_rng(seed).normal(0, 0.4, (n, 2))
    A = np.zeros((n, n))
    A[links[:, 0], links[:, 1]] = A[links[:, 1], links[:, 0]] = 1
    for t in range(steps):
        d = X[:, None] - X[None]
        r2 = (d**2).sum(-1) + 1e-5
        force = (d * (k**2 / r2 - 0.6 * A * np.sqrt(r2) / k)[..., None]).sum(1) - 0.5 * X
        size = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
        X += force / size * np.minimum(size, 0.08 * (1 - t / steps) + 0.003)
    return X


def fitted_exponent(degree, k_min):
    """Maximum likelihood for P(k) ~ k^-gamma in the tail k >= k_min (Clauset, Shalizi & Newman, 2009)."""
    tail = degree[degree >= k_min]
    return 1 + len(tail) / np.log(tail / (k_min - 0.5)).sum()


# --- compute ------------------------------------------------------------
degree, links = grow(NODES, M, BETA, ATTRACTIVENESS)
ks, counts = np.unique(degree, return_counts=True)
at_least = counts[::-1].cumsum()[::-1] / NODES             # share of nodes with >= k links
k = np.geomspace(M, 1.4 * degree.max(), 300)
power_law = M * (M + 1) / (k * (k + 1))                    # exact for beta = 1
exponential = (M / (M + 1)) ** (k - M)                     # exact for beta = 0

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["net", "net"], ["tail", "age"]], figsize=(9, 8.4), height_ratios=[1.4, 1], layout="constrained")
early = links[links[:, 0] < SHOWN]                         # links are stored as (newcomer, older node)
small = np.bincount(early.ravel(), minlength=SHOWN)
X, order = spring_layout(SHOWN, early), np.argsort(-small)
for i, j in early:
    ax["net"].plot(*X[[i, j]].T, color="0.7", lw=0.8, alpha=0.6, zorder=1)
ax["net"].scatter(*X[order].T, s=10 + 14 * small[order], c=-np.log(1 + order), vmin=-6.5, edgecolor="white", lw=0.5, zorder=2)
ax["net"].set_title(f"the first {SHOWN} nodes (dark = early, size = links)")
ax["net"].axis("off")

ax["tail"].loglog(k, power_law, color="C1", label="theory for β = 1 (power law)")
ax["tail"].loglog(k, exponential, "--", color="C2", label="theory for β = 0 (exponential)")
ax["tail"].loglog(ks, at_least, "o", color="C0", ms=3.5, label="grown network")
ax["tail"].set(xlabel="links k", ylabel="share of nodes with ≥ k links", ylim=(0.4 / NODES, 1.6))
ax["tail"].legend(loc="lower left")

arrival = np.arange(1, NODES + 1)
ax["age"].loglog(arrival, degree, ".", color="C0", ms=3, alpha=0.35)
ax["age"].loglog(arrival, M * np.sqrt(NODES / arrival), color="C1", label="m·√(n / arrival), expected for β = 1")
ax["age"].set(xlabel="arrival number", ylabel="links today")
ax["age"].legend()

print(f"average / median links     {degree.mean():.1f} / {np.median(degree):.0f}")
print(f"biggest hub                {degree.max()} links, {degree.max() / (NODES - 1):.1%} of all others")
print(f"link ends of the top 1%    {np.sort(degree)[-NODES // 100:].sum() / degree.sum():.0%}")
print(f"exponent fitted (k >= {5 * M})  {fitted_exponent(degree, 5 * M):.2f}")
print(f"first 100 nodes            {(degree[:100] < 10).sum()} of them have fewer than 10 links")
plt.show()
