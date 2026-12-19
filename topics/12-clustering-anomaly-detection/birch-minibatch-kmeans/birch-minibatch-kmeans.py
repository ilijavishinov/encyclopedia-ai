"""BIRCH & mini-batch k-means: clustering big data.

BIRCH reads the data once and keeps only small summaries (count, sum, sum of squares);
mini-batch k-means learns from small random samples. Both are compared with full k-means.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
THRESHOLD = 0.08   # BIRCH: largest radius of a summary
BRANCHING = 8      # BIRCH: entries per tree node
BATCH = 32         # mini-batch size
SEED = 2
N, K = 6000, 8

rng = np.random.default_rng(SEED)


def make_data():
    centres = []
    while len(centres) < K:
        c = rng.uniform([-1.6, -1], [1.6, 1])
        if all(((c - q) ** 2).sum() > 0.45 for q in centres):
            centres.append(c)
    sd, which = rng.uniform(0.1, 0.18, K), rng.integers(K, size=N)
    return np.array(centres)[which] + sd[which, None] * rng.normal(size=(N, 2))


def sq_dist(A, B):
    return ((A[:, None] - B) ** 2).sum(-1)


def loss(C):
    return sq_dist(X, C).min(1).mean()


# --- BIRCH --------------------------------------------------------------
class CF:
    """Clustering feature: three running totals, enough to know centre and radius."""
    def __init__(self, n=0, ls=(0.0, 0.0), ss=0.0, child=None):
        self.n, self.x, self.y, self.ss, self.child = n, ls[0], ls[1], ss, child

    def add(self, other):
        self.n, self.x, self.y, self.ss = self.n + other.n, self.x + other.x, self.y + other.y, self.ss + other.ss

    def radius_with(self, o):
        n, x, y, ss = self.n + o.n, self.x + o.x, self.y + o.y, self.ss + o.ss
        return max(0.0, ss / n - (x * x + y * y) / n**2) ** 0.5

    def distance(self, o):
        return (self.x / self.n - o.x / o.n) ** 2 + (self.y / self.n - o.y / o.n) ** 2


def insert(node, point):
    """Add a point to a node (a list of CFs). Returns two CFs if the node had to be split."""
    counter["birch"] += len(node)
    closest = min(node, key=point.distance, default=None)
    if closest is not None and closest.child is not None:
        halves = insert(closest.child, point)
        if halves:
            node.remove(closest)
            node += halves
        else:
            closest.add(point)
    elif closest is not None and closest.radius_with(point) <= THRESHOLD:
        closest.add(point)                       # absorbed by an existing summary
    else:
        node.append(point)                       # starts a new summary
    if len(node) <= BRANCHING:
        return None
    pairs = [(a.distance(b), i, j) for i, a in enumerate(node) for j, b in enumerate(node[:i])]
    counter["birch"] += len(pairs)
    _, i, j = max(pairs)                         # the two farthest entries become the seeds
    groups = [], []
    for e in node:
        groups[e.distance(node[i]) > e.distance(node[j])].append(e)
    halves = []
    for group in groups:
        parent = CF(child=group)
        for e in group:
            parent.add(e)
        halves.append(parent)
    return halves


def leaves(node):
    return [leaf for e in node for leaf in (leaves(e.child) if e.child is not None else [e])]


# --- k-means, full and mini-batch ---------------------------------------
def plus_plus(P, w):
    C = P[[rng.choice(len(P), p=w / w.sum())]]
    while len(C) < K:
        d = w * sq_dist(P, C).min(1)
        C = np.vstack([C, P[rng.choice(len(P), p=d / d.sum())]])
    return C


def lloyd(P, w, C, rounds=60):
    path = [C]
    for _ in range(rounds):
        label = sq_dist(P, C).argmin(1)
        C = np.array([np.average(P[label == j], axis=0, weights=w[label == j]) if (label == j).any() else C[j]
                      for j in range(K)])
        path.append(C)
        if np.allclose(path[-1], path[-2], atol=1e-4):
            break
    return path


def mini_batch(C, evaluations):
    C, count, curve = C.copy(), np.zeros(K), []
    check = 64
    for done in range(BATCH * K, evaluations + 1, BATCH * K):
        batch = X[rng.integers(N, size=BATCH)]
        for x, j in zip(batch, sq_dist(batch, C).argmin(1)):
            count[j] += 1
            C[j] += (x - C[j]) / count[j]        # step 1/count: the centre is a running average
        if done >= check:
            curve.append((done, loss(C)))
            check = done * 1.2
    return C, np.array(curve)


# --- compute ------------------------------------------------------------
X, counter, root = make_data(), {"birch": 0}, []
for x, y in X.tolist():
    root = insert(root, CF(1, (x, y), x * x + y * y)) or root
summaries = leaves(root)
P = np.array([[e.x / e.n, e.y / e.n] for e in summaries])
w = np.array([e.n for e in summaries], float)
R = np.array([e.radius_with(CF()) for e in summaries])
runs = [lloyd(P, w, plus_plus(P, w), 25)[-1] for _ in range(20)] if len(P) > K else [P]
birch = min(runs, key=lambda C: w @ sq_dist(P, C).min(1))

sample, ones = X[:300], np.ones(N)
paths = [lloyd(X, ones, plus_plus(sample, ones[:300])) for _ in range(5)]
path = min(paths, key=lambda p: loss(p[-1]))
full = np.array([(N * K * (i + 1), loss(C)) for i, C in enumerate(path)])
mb_centres, mb = mini_batch(path[0], 2 * N * K)
best = min(full[-1, 1], loss(birch))

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 9), height_ratios=[1.5, 1], layout="constrained")
a.plot(*X.T, ",", color="0.6")
for j in range(K):
    for (px, py), r in zip(P[sq_dist(P, birch).argmin(1) == j], R[sq_dist(P, birch).argmin(1) == j]):
        a.add_patch(plt.Circle((px, py), max(r, 0.01), fc=f"C{j}", ec=f"C{j}", alpha=0.45))
a.plot(*birch.T, "kx", ms=10, mew=3, label="centres from the BIRCH summaries")
a.plot(*mb_centres.T, "o", ms=12, mfc="none", mec="k", label="mini-batch k-means centres")
a.set(title=f"{N} points summarised by {len(P)} clustering features", aspect="equal")
a.legend(loc="upper right")
b.semilogx(full[:, 0], full[:, 1] / best, "o-", color="0.5", ms=4, label="full k-means (dot = one pass)")
b.semilogx(mb[:, 0], mb[:, 1] / best, color="C1", label=f"mini-batch, b = {BATCH}")
b.semilogx(counter["birch"], loss(birch) / best, "o", ms=9, label="BIRCH (one pass)")
b.axhline(1, color="0.6", ls="--", lw=1)
b.set(xlabel="distance computations", ylabel="loss / best known")
b.legend()

print(f"BIRCH: {len(P)} summaries ({N / len(P):.1f} points each), {counter['birch']:,} distances, "
      f"loss {loss(birch) / best:.3f} x best")
within = mb[mb[:, 1] < 1.01 * best]
print(f"mini-batch: loss {mb[-1, 1] / best:.3f} x best" +
      (f", within 1% after {within[0, 0]:,.0f} distances" if len(within) else ""))
print(f"full k-means: loss {full[-1, 1] / best:.3f} x best, {N * K:,} distances per pass, {len(path) - 1} passes")
plt.show()
