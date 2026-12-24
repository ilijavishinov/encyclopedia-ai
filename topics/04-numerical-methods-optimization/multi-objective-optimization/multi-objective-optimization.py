"""Multi-objective optimization: NSGA-II finds a whole Pareto front; the weighted sum cannot reach its non-convex parts.

Runs NSGA-II (fast non-dominated sorting, crowding distance, SBX crossover, polynomial mutation, elitist merge)
on a ZDT test problem with 5 variables, tracks the hypervolume, and compares with the weighted-sum and
epsilon-constraint answers on the true front.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROB = "zdt1"      # "zdt1" (convex front), "zdt2" (non-convex) or "zdt3" (disconnected)
N = 60             # population size, 8 .. 200
G = 120            # generations
W = 0.5            # weight on f1 for the weighted sum, and the cap on f2 for the epsilon-constraint
SEED = 1

NV, REF = 5, np.array([1.1, 1.1])
H = {"zdt1": lambda f1, g: 1 - np.sqrt(f1 / g),
     "zdt2": lambda f1, g: 1 - (f1 / g) ** 2,
     "zdt3": lambda f1, g: 1 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1)}[PROB]
rng = np.random.default_rng(SEED)


def evaluate(X):                       # both objectives, to be minimised
    g = 1 + 9 * X[:, 1:].sum(1) / (NV - 1)
    return np.column_stack([X[:, 0], g * H(X[:, 0], g)])


def nd_sort(F):                        # fast non-dominated sorting: rank 0 = non-dominated
    le, lt = (F[:, None, :] <= F[None, :, :]).all(2), (F[:, None, :] < F[None, :, :]).any(2)
    dom = le & lt                      # dom[p, q]: p dominates q
    cnt, rank, r = dom.sum(0), np.full(len(F), -1), 0
    front = np.flatnonzero(cnt == 0)
    while front.size:
        rank[front] = r
        cnt = cnt - dom[front].sum(0)
        cnt[rank >= 0] = -1
        front, r = np.flatnonzero(cnt == 0), r + 1
    return rank


def crowding(F, rank):                 # gap to the two neighbours within each front, ends infinite
    d = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.flatnonzero(rank == r)
        for m in range(2):
            s = idx[np.argsort(F[idx, m])]
            span = F[s[-1], m] - F[s[0], m] or 1.0
            d[s[0]] = d[s[-1]] = np.inf
            d[s[1:-1]] += (F[s[2:], m] - F[s[:-2], m]) / span
    return d


def children(X, rank, crowd, eta_c=15, eta_m=20):
    n = len(X)
    a, b = rng.integers(n, size=(2, n))                   # binary tournaments: lower front, then less crowded
    win = np.where((rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b])), a, b)
    P1, P2 = X[win[0::2]], X[win[1::2]]
    u = rng.random(P1.shape)                              # simulated binary crossover
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
    swap = (rng.random(P1.shape) < 0.5) & (rng.random((len(P1), 1)) < 0.9)
    beta = np.where(swap, beta, 1.0)
    C = np.clip(np.vstack([0.5 * ((1 + beta) * P1 + (1 - beta) * P2), 0.5 * ((1 - beta) * P1 + (1 + beta) * P2)]), 0, 1)[:n]
    u, hit = rng.random(C.shape), rng.random(C.shape) < 1 / NV   # polynomial mutation
    de = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
    return np.clip(C + hit * de, 0, 1)


def hypervolume(F):                    # area dominated by the points, up to the reference point
    F = F[(F < REF).all(1)]
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    area, prev = 0.0, REF[1]
    for f1, f2 in F:
        if f2 < prev:
            area += (REF[0] - f1) * (prev - f2)
            prev = f2
    return area


# --- NSGA-II ------------------------------------------------------------
X = rng.random((N, NV))
F = evaluate(X)
rank = nd_sort(F)
crowd = crowding(F, rank)
hv_hist = [hypervolume(F)]
for gen in range(G):
    Xm = np.vstack([X, children(X, rank, crowd)])         # parents + children, 2N designs
    Fm = evaluate(Xm)
    rm = nd_sort(Fm)
    cm = crowding(Fm, rm)
    keep = np.lexsort((-cm, rm))[:N]                      # best N by front, then by crowding
    X, F = Xm[keep], Fm[keep]
    rank = nd_sort(F)
    crowd = crowding(F, rank)
    hv_hist.append(hypervolume(F[rank == 0]))

# --- the true front (g = 1, non-dominated part) and the two scalarisations ---
f1 = np.linspace(0, 1, 2001)
f2 = H(f1, 1.0)
front = np.column_stack([f1, f2])[f2 < np.minimum.accumulate(np.r_[np.inf, f2[:-1]])]
ws = lambda w: front[np.argmin(w * front[:, 0] + (1 - w) * front[:, 1])]
sweep = np.array([ws(w) for w in np.linspace(0, 1, 21)])
feas = front[front[:, 1] <= W]
eps = feas[np.argmin(feas[:, 0])] if len(feas) else None
hv_true = hypervolume(front)

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", width_ratios=[1.4, 1])
gaps = np.flatnonzero(np.diff(front[:, 0]) > 0.01) + 1
for i, piece in enumerate(np.split(front, gaps)):
    ax.plot(piece[:, 0], piece[:, 1], "k-", lw=2, label="true Pareto front" if i == 0 else None)
nd = rank == 0
ax.scatter(*F[~nd].T, s=14, color="0.5", label="NSGA-II: dominated")
ax.scatter(*F[nd].T, s=18, color="C0", zorder=3, label="NSGA-II: non-dominated")
ax.scatter(*sweep.T, s=60, facecolors="none", edgecolors="C1", lw=1.5, label="weighted sum, 21 weights")
if eps is not None:
    ax.axhline(W, color="C2", lw=1, ls="--")
    ax.scatter(*eps, s=80, color="C2", marker="s", zorder=4, label=f"ε-constraint answer, ε = {W}")
ax.set(xlabel="f1", ylabel="f2", xlim=(-0.03, 1.1), title=f"{PROB.upper()}: population after {G} generations")
ax.legend(fontsize=8)
bx.plot(hv_hist, color="C0", lw=2, label="population's front")
bx.axhline(hv_true, color="k", ls="--", lw=1, label="true front")
bx.set(xlabel="generation", ylabel="hypervolume", title="hypervolume, reference point (1.1, 1.1)")
bx.legend(fontsize=8)

print(f"{PROB}, N={N}, G={G}: {nd.sum()} of {N} non-dominated, hypervolume {hv_hist[-1]:.4f} "
      f"of {hv_true:.4f} ({100 * hv_hist[-1] / hv_true:.1f}%)")
print(f"weighted sum: 21 weights give {len(np.unique(sweep, axis=0))} different points, "
      f"{(sweep[:, 0] > 0.999).sum()} of them at the end (1, 0)")
plt.show()
