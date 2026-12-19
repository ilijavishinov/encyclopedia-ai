"""Clustering coefficient, triads & network motifs.

Counts triangles and other small patterns in a network and compares the counts
with shuffled copies in which every node keeps its number of links.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "karate"   # karate (real), friends (simulated), gene (simulated, directed)
PLANTED = 0.6        # simulated networks: share of structure built in (0 = purely random)
COPIES = 300         # shuffled copies
SEED = 2

KARATE = """1-0 2-0 2-1 3-0 3-1 3-2 4-0 5-0 6-0 6-4 6-5 7-0 7-1 7-2 7-3 8-0 8-2 9-2 10-0 10-4 10-5 11-0 12-0
12-3 13-0 13-1 13-2 13-3 16-5 16-6 17-0 17-1 19-0 19-1 21-0 21-1 25-23 25-24 27-2 27-23 27-24 28-2 29-23
29-26 30-1 30-8 31-0 31-24 31-25 31-28 32-2 32-8 32-14 32-15 32-18 32-20 32-22 32-23 32-29 32-30 32-31
33-8 33-9 33-13 33-14 33-15 33-18 33-19 33-20 33-22 33-23 33-26 33-27 33-28 33-29 33-30 33-31 33-32"""
rng = np.random.default_rng(SEED)


def friends_network(n=40, m=90):
    """With probability PLANTED a new friendship goes to a friend's friend, otherwise to anybody."""
    A, fails = np.zeros((n, n), int), 0
    while A.sum() < 2 * m:
        a, c = rng.integers(n, size=2)
        if rng.random() < PLANTED and A[a].any() and fails < 200:  # 200 fails: all groups are complete
            c = rng.choice(np.flatnonzero(A[rng.choice(np.flatnonzero(A[a]))]))
        new = a != c and not A[a, c]
        fails = 0 if new else fails + 1
        if new:
            A[a, c] = A[c, a] = 1
    return A


def gene_network(n=60, regulators=25, m=75, loops=12):
    """Directed. First plant feed-forward loops x->y, y->z, x->z, then add random links."""
    A, planted = np.zeros((n, n), int), 0
    while planted < round(PLANTED * loops):
        x, y, z = *rng.integers(regulators, size=2), rng.integers(regulators, n)
        if x != y and not (A[x, y] or A[y, x] or A[y, z] or A[x, z]):
            A[x, y] = A[y, z] = A[x, z] = 1
            planted += 1
    while A.sum() < m:
        a, b = rng.integers(regulators), rng.integers(n)
        A[a, b] = a != b or A[a, b]
    return A


def count_undirected(A):
    """Triangles and the six connected patterns of four nodes, by counting common neighbours."""
    d, common = A.sum(1), A @ A
    upper = np.triu(np.ones_like(A), 1)
    edge, pairs = upper * A, common * (common - 1) / 2
    in_triangles = (common * A).sum(1) / 2
    triangles = in_triangles.sum() / 3
    four = sum(A[np.ix_(c, c)].sum() / 2 for i, j in zip(*np.nonzero(edge)) for c in [np.flatnonzero(A[i] & A[j])]) / 6
    # these counts include patterns with extra links ...
    paths = (edge * np.outer(d - 1, d - 1)).sum() - 3 * triangles
    stars, squares = (d * (d - 1) * (d - 2) / 6).sum(), (upper * pairs).sum() / 2
    tails, diagonals = (in_triangles * (d - 2)).sum(), (edge * pairs).sum()
    # ... which are subtracted here to get the exact patterns
    return np.array([triangles, paths - 4 * squares - 2 * tails + 6 * diagonals - 12 * four,
                     stars - tails + 2 * diagonals - 4 * four, squares - diagonals + 3 * four,
                     tails - 4 * diagonals + 12 * four, diagonals - 6 * four, four])


def count_directed(A):
    """Some of the 13 connected patterns of three nodes, all without two-way links."""
    one_way = A * (1 - A.T)
    free = 1 - np.sign(A + A.T + np.eye(len(A), dtype=int))      # pairs that are not linked at all
    out2, in2, chain = one_way @ one_way.T, one_way.T @ one_way, one_way @ one_way
    return np.array([(out2 * free).sum() / 2, (in2 * free).sum() / 2, (chain * free).sum(),
                     (chain * one_way).sum(), (chain * one_way.T).sum() / 3])


def swap_links(A, rounds, directed):
    """Swap the ends of two random links, many times. Every node keeps its degree."""
    a, b = np.nonzero(A if directed else np.triu(A))
    links, m = np.c_[a, b], len(a)
    for i, j, flip in zip(*rng.integers(m, size=(2, rounds * m)), rng.random(rounds * m) < 0.5):
        (a, b), (c, d) = links[i], links[j]
        if flip and not directed:
            c, d = d, c
        if i == j or a == d or b == c or A[a, d] or A[c, b]:
            continue                                             # would create a loop or a double link
        for x, y, value in [(a, b, 0), (c, d, 0), (a, d, 1), (c, b, 1)]:
            A[x, y] = value
            if not directed:
                A[y, x] = value
        links[i], links[j] = (a, d), (c, b)


# --- compute ------------------------------------------------------------
directed = NETWORK == "gene"
if NETWORK == "karate":
    A = np.zeros((34, 34), int)
    for link in KARATE.split():
        i, j = map(int, link.split("-"))
        A[i, j] = A[j, i] = 1
else:
    A = gene_network() if directed else friends_network()
count = count_directed if directed else count_undirected
NAMES = (["one to two", "two to one", "chain", "feed-forward loop", "feedback loop"] if directed else
         ["triangle", "path", "star", "square", "triangle\nwith tail", "square with\ndiagonal", "all four\nlinked"])
main = 3 if directed else 0
real = count(A)
B = A.copy()
swap_links(B, 10, directed)
null = []
for _ in range(COPIES):
    swap_links(B, 3, directed)
    null.append(count(B))
null = np.array(null)
z = (real - null.mean(0)) / np.maximum(null.std(0, ddof=1), 1e-9)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1.5, 1], layout="constrained")
bars = left.bar(NAMES, z, color=["C6" if i == main else "C0" for i in range(len(z))])
left.bar_label(bars, fmt="%.1f", padding=2, fontsize=8.5)
left.axhspan(-2, 2, color="0.6", alpha=0.2)
left.axhline(0, color="0.4", lw=1)
left.tick_params(axis="x", labelsize=7.5)
left.set(title=f"{NETWORK}: z-score of each pattern", ylabel="standard deviations from chance")
right.hist(null[:, main], bins=np.arange(null[:, main].min() - 0.5, null[:, main].max() + 1.5), color="0.65")
right.axvline(real[main], color="C6", lw=2.5, label="real network")
right.set(title=f"{NAMES[main]}: count in {COPIES} shuffled copies", xlabel="copies of the pattern")
right.legend()

if not directed:
    d, in_triangles = A.sum(1), (A @ A * A).sum(1) / 2
    local = in_triangles / np.maximum(d * (d - 1) / 2, 1)
    chains = (d * (d - 1) / 2).sum()
    print(f"average clustering C   {local.mean():.3f}  (node 1: {in_triangles[0]:.0f} of {d[0] * (d[0] - 1) // 2} pairs linked)")
    print(f"transitivity T         {3 * real[0] / chains:.3f}, in shuffled copies {3 * null[:, 0].mean() / chains:.3f}")
    print(f"chance formula for T   {((d**2).mean() - d.mean()) ** 2 / (len(A) * d.mean() ** 3):.3f}")
for name, r, m, s in zip(NAMES, real, null.mean(0), z):
    print(f"{' '.join(name.split()):<22} {r:5.0f}   shuffled {m:7.1f}   z = {s:5.1f}")
plt.show()
