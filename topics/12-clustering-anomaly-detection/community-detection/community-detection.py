"""Community detection: modularity & the Louvain method.

Finds groups in a network by moving nodes between communities as long as modularity
rises, then shrinking communities to super-nodes and repeating.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "planted"   # planted, karate, ring, random
MIXING = 0.2          # planted network: share of links that leave the group
RESOLUTION = 1.0      # larger = more, smaller communities
SEED = 1

KARATE = """2-1 3-1 3-2 4-1 4-2 4-3 5-1 6-1 7-1 7-5 7-6 8-1 8-2 8-3 8-4 9-1 9-3 10-3 11-1 11-5 11-6 12-1 13-1 13-4
14-1 14-2 14-3 14-4 17-6 17-7 18-1 18-2 20-1 20-2 22-1 22-2 26-24 26-25 28-3 28-24 28-25 29-3 30-24 30-27 31-2 31-9
32-1 32-25 32-26 32-29 33-3 33-9 33-15 33-16 33-19 33-21 33-23 33-24 33-30 33-31 33-32 34-9 34-10 34-14 34-15 34-16
34-19 34-20 34-21 34-23 34-24 34-27 34-28 34-29 34-30 34-31 34-32 34-33"""


def make_network(rng):
    """Adjacency matrix and the true groups (None if there are none)."""
    if NETWORK == "karate":
        edges = np.array([e.split("-") for e in KARATE.split()], int) - 1
        n, truth = 34, np.ones(34, int)
        truth[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]] = 0      # who followed the instructor
    elif NETWORK == "ring":                        # 30 cliques of 5 nodes, one link to the next clique
        n, truth = 150, np.arange(150) // 5
        edges = [(5 * c + a, 5 * c + b) for c in range(30) for a in range(5) for b in range(a)]
        edges = np.array(edges + [(5 * c + 2, 5 * ((c + 1) % 30)) for c in range(30)])
    else:
        n, truth = 60, np.arange(60) % 4
        mixing = MIXING if NETWORK == "planted" else 0.75        # 0.75 = groups make no difference
        p = np.where(truth[:, None] == truth, 8 * (1 - mixing) / 14, 8 * mixing / 45)
        edges = np.argwhere(np.tril(rng.uniform(size=(n, n)) < p, -1))
        truth = truth if NETWORK == "planted" else None
    A = np.zeros((n, n))
    A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = 1
    return A, truth


def modularity(A, label, resolution):
    degree, two_m = A.sum(1), A.sum()
    same = label[:, None] == label
    return ((A - resolution * np.outer(degree, degree) / two_m) * same).sum() / two_m


def louvain(A, resolution, rng):
    """Returns the final labels and the labels after every single move."""
    W, two_m = A.copy(), A.sum()                   # W: weights between (super-)nodes
    owner, history = np.arange(len(A)), [np.arange(len(A))]
    while True:
        degree, label = W.sum(1), np.arange(len(W))
        order, moved_at_all, moved = rng.permutation(len(W)), False, True
        while moved:
            moved = False
            for i in order:
                members = np.eye(len(W))[label]    # one column per community
                members[i] = 0                     # take node i out of its community
                links, size = W[i] @ members, degree @ members
                gain = 2 * links / two_m - 2 * resolution * degree[i] * size / two_m**2
                gain[(links == 0) & (np.arange(len(W)) != label[i])] = -np.inf      # only neighbours
                if gain.max() > gain[label[i]] + 1e-12:
                    label[i] = gain.argmax()
                    moved = moved_at_all = True
                    history.append(label[owner])
        if not moved_at_all:
            return np.unique(owner, return_inverse=True)[1], history
        small = np.unique(label, return_inverse=True)[1]
        members = np.eye(small.max() + 1)[small]
        W = members.T @ W @ members                # shrink communities to super-nodes
        owner = small[owner]


def layout(A, rng, rounds=300):
    """Force-directed drawing: links pull, all pairs push."""
    n = len(A)
    if NETWORK == "ring":
        a, b = 2 * np.pi * (np.arange(n) // 5) / 30, 2 * np.pi * (np.arange(n) % 5) / 5
        return np.c_[np.cos(a) + 0.07 * np.cos(a + b), np.sin(a) + 0.07 * np.sin(a + b)]
    P, k = rng.normal(0, 0.5, (n, 2)), 1.1 / np.sqrt(n)
    for t in range(rounds):
        diff = P[:, None] - P
        d = np.sqrt((diff**2).sum(-1) + 1e-6)
        force = (diff * (k**2 / d**2 - 0.35 * A * d / k)[..., None]).sum(1) - 0.08 * P
        length = np.linalg.norm(force, axis=1, keepdims=True)
        P += force / length * np.minimum(length, 0.1 * (1 - t / rounds) + 0.002)
    return P


def adjusted_rand(a, b):
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    pairs = lambda m: (m * (m - 1) / 2).sum()
    rows, cols = pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * cols / pairs(np.array([len(a)]))
    return (pairs(table) - expected) / max((rows + cols) / 2 - expected, 1e-12)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
A, truth = make_network(rng)
label, history = louvain(A, RESOLUTION, rng)
Q = [modularity(A, h, RESOLUTION) for h in history]
resolutions = np.logspace(-1, np.log10(4), 14)
communities = [louvain(A, g, rng)[0].max() + 1 for g in resolutions]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["net", "net"], ["net", "net"], ["q", "res"]], figsize=(8.5, 9.5), layout="constrained")
P = layout(A, rng)
for i, j in np.argwhere(np.tril(A)):
    same = label[i] == label[j]
    ax["net"].plot(*P[[i, j]].T, color=f"C{label[i] % 8}" if same else "0.75", lw=1.6 if same else 0.8, zorder=1)
ax["net"].scatter(*P.T, c=[f"C{c % 8}" for c in label], s=60 if len(A) < 100 else 14, edgecolor="white", lw=0.6, zorder=2)
ax["net"].set(title=f"{label.max() + 1} communities (grey: links between them)", aspect="equal")
ax["net"].axis("off")
ax["q"].plot(Q)
ax["q"].set(title="modularity during the search", xlabel="moves")
ax["res"].semilogx(resolutions, communities, "o-", color="C2", ms=4)
ax["res"].axvline(RESOLUTION, color="k", ls="--", lw=1)
ax["res"].set(title="communities for every resolution", xlabel="resolution")

print(f"{len(A)} nodes, {A.sum() / 2:.0f} links, {label.max() + 1} communities, modularity {Q[-1]:.3f}")
if truth is not None:
    print(f"true groups: modularity {modularity(A, truth, RESOLUTION):.3f}, agreement (ARI) {adjusted_rand(label, truth):.2f}")
orders = [louvain(A, RESOLUTION, rng)[0] for _ in range(8)]
print("8 other node orders, communities:", *[o.max() + 1 for o in orders])
print("                      modularity:", *[f"{modularity(A, o, RESOLUTION):.3f}" for o in orders])
plt.show()
