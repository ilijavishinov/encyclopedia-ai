"""Node embeddings: DeepWalk and node2vec.

Takes (optionally steered) random walks on a network, trains skip-gram vectors
with negative sampling on them, and compares the result with the matrix formula
that DeepWalk implicitly factorises.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "karate"   # karate, groups, barbell
P = 1.0              # return parameter: small = turns back often
Q = 1.0              # in-out parameter: small = moves away, large = stays near
WINDOW = 4
DIM = 8
PASSES = 150         # every pass starts one walk at each node
SEED = 11
WALK_LENGTH, NEGATIVES = 40, 5

KARATE = """2-1 3-1 3-2 4-1 4-2 4-3 5-1 6-1 7-1 7-5 7-6 8-1 8-2 8-3 8-4 9-1 9-3 10-3 11-1 11-5 11-6 12-1 13-1 13-4
14-1 14-2 14-3 14-4 17-6 17-7 18-1 18-2 20-1 20-2 22-1 22-2 26-24 26-25 28-3 28-24 28-25 29-3 30-24 30-27 31-2 31-9
32-1 32-25 32-26 32-29 33-3 33-9 33-15 33-16 33-19 33-21 33-23 33-24 33-30 33-31 33-32 34-9 34-10 34-14 34-15 34-16
34-19 34-20 34-21 34-23 34-24 34-27 34-28 34-29 34-30 34-31 34-32 34-33"""
rng = np.random.default_rng(SEED)


def make_network():
    """Adjacency matrix and a group (only used for colours and for checking)."""
    if NETWORK == "karate":
        edges, group = np.array([e.split("-") for e in KARATE.split()], int) - 1, np.ones(34, int)
        group[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]] = 0
    elif NETWORK == "groups":
        group = np.arange(60) % 4
        chance = np.where(group[:, None] == group, 0.42, 0.035)
        edges = np.argwhere(np.tril(rng.uniform(size=(60, 60)) < chance, -1))
    else:                            # two cliques of 10, joined by a path of 10
        edges = [(o + i, o + j) for o in (0, 20) for i in range(10) for j in range(i)]
        edges, group = np.array(edges + [(i, i + 1) for i in range(9, 20)]), np.repeat([0, 2, 1], 10)
    A = np.zeros((len(group), len(group)))
    A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = 1
    return A, group


def walk(start):
    """A node2vec walk: the next step depends on where the walk came from."""
    path = [start, rng.choice(neighbours[start])]
    while len(path) < WALK_LENGTH:
        previous, here = path[-2], path[-1]
        options = neighbours[here]
        weight = np.where(options == previous, 1 / P, np.where(A[previous, options] > 0, 1, 1 / Q))
        path.append(options[np.searchsorted(np.cumsum(weight), rng.uniform() * weight.sum())])
    return np.array(path)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def hop_distances(A):
    D, reach = np.where(A > 0, 1.0, np.inf), A + np.eye(len(A)) > 0
    np.fill_diagonal(D, 0)
    for hop in range(2, len(A)):
        new = (reach @ A > 0) & ~reach
        D[new], reach = hop, reach | new
    return D


# --- train --------------------------------------------------------------
A, group = make_network()
n, degree = len(A), A.sum(1)
neighbours = [np.flatnonzero(row) for row in A]
i, j = np.meshgrid(np.arange(WALK_LENGTH), np.arange(WALK_LENGTH), indexing="ij")
in_window = (abs(i - j) <= WINDOW) & (i != j)
i, j = i[in_window], j[in_window]
Z, C = rng.uniform(-0.5, 0.5, (2, n, DIM)) / DIM      # a node vector and a context vector per node
pair_hops, distinct, distance = [], [], hop_distances(A)
for step in range(PASSES):
    rate = 0.05 * max(0.1, 1 - step / PASSES)
    for start in rng.permutation(n):
        path = walk(start)
        distinct.append(len(set(path)))
        pair_hops.append(distance[path[i], path[j]])
        for part in np.array_split(rng.permutation(len(i)), 8):    # small batches of pairs
            node = path[i[part]][:, None]
            negative = rng.choice(n, (len(part), NEGATIVES), p=degree / degree.sum())
            other = np.c_[path[j[part]], negative]                 # 1 real context, then the negatives
            z, c = Z[node[:, 0]], C[other]
            error = (np.arange(NEGATIVES + 1) == 0) - sigmoid(np.einsum("bd,bkd->bk", z, c))
            np.add.at(Z, node[:, 0], rate * np.einsum("bk,bkd->bd", error, c))
            np.add.at(C, other, rate * error[..., None] * z[:, None])

# --- check --------------------------------------------------------------
similarity = unit(Z) @ unit(Z).T
nearest = np.argsort(-(similarity - 9 * np.eye(n)), axis=1)[:, :3]
purity = (group[nearest] == group[:, None]).mean()
chance = np.mean([(group == g).sum() - 1 for g in group]) / (n - 1)
step_matrix = A / degree[:, None]
visits = sum(np.linalg.matrix_power(step_matrix, r) for r in range(1, WINDOW + 1))
reached = visits > 0
formula = np.log(degree.sum() * visits[reached] / (NEGATIVES * WINDOW * np.broadcast_to(degree, (n, n))[reached]))
learned = (Z @ C.T)[reached]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["hops", "match"]], figsize=(9, 8), height_ratios=[1.5, 1], layout="constrained")
centred = Z - Z.mean(0)
points = centred @ np.linalg.svd(centred)[2][:2].T                 # principal components, only for drawing
for a, b in np.argwhere(np.triu(A)):
    ax["map"].plot(*points[[a, b]].T, color="0.85", lw=0.7, zorder=1)
for g in np.unique(group):
    ax["map"].scatter(*points[group == g].T, s=45, color=f"C{g}", edgecolor="white", zorder=2, label=f"group {g + 1}")
ax["map"].set(title=f"{NETWORK}: {DIM}-dimensional vectors, seen in their 2 main directions", xticks=[], yticks=[])
ax["map"].legend()
share = np.bincount(np.concatenate(pair_hops).astype(int), minlength=6) / sum(map(len, pair_hops))
ax["hops"].bar(range(len(share)), share, color="C3")
ax["hops"].set(title=f"training pairs (p = {P:g}, q = {Q:g})", xlabel="hops between the two nodes", ylabel="share")
ax["match"].scatter(formula, learned, s=8, alpha=0.4)
ax["match"].axline((formula.mean(), formula.mean()), slope=1, color="k", lw=1, label="equal")
ax["match"].set(title="what DeepWalk factorises" if P == Q == 1 else "formula only holds for p = q = 1",
                xlabel="matrix formula", ylabel="learned dot product")
ax["match"].legend()

print(f"network                        {NETWORK}: {n} nodes, {int(A.sum() / 2)} links")
print(f"different nodes per walk       {np.mean(distinct):.1f} in {WALK_LENGTH} steps")
print(f"3 nearest vectors, same group  {purity:.0%} (chance {chance:.0%})")
if P == Q == 1:
    print(f"correlation with the formula   {np.corrcoef(formula, learned)[0, 1]:.2f}")
if NETWORK == "barbell":
    inside = (similarity[:9, :9].sum() - 9) / 72
    print(f"similarity inside a clique     {inside:.2f}, between the cliques {similarity[:9, 21:].mean():.2f}")
plt.show()
