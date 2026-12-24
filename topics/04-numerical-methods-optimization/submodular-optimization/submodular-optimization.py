"""Submodular maximisation: greedy and lazy greedy site selection against the brute-force optimum.

300 demand points on a map, m candidate sites, choose k. The score is coverage (share of demand within radius r),
facility location (soft coverage) or facility location plus a square-root diversity reward over four districts.
All three have diminishing returns, so greedy is guaranteed at least 1 - (1 - 1/k)^k of the best set.
"""
from itertools import combinations
from math import comb

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OBJ = "cov"        # "cov" (coverage), "fl" (facility location) or "div" (facility location + diversity)
K = 5              # budget: number of sites to choose
RADIUS = 0.12      # coverage radius; for facility location the similarity is exp(-d^2 / 2 r^2)
M = 25             # candidate sites (brute force only when the number of sets is small)
LAM = 0.5          # weight of the diversity reward
SEED = 1

rng = np.random.default_rng(SEED)
share = np.array([0.35, 0.25, 0.2, 0.1, 0.1])                 # four clusters + 10% background
centres, spread = 0.15 + 0.7 * rng.random((4, 2)), 0.035 + 0.05 * rng.random(4)
which = rng.choice(5, size=300, p=share)
dem = np.where(which[:, None] < 4, centres[np.minimum(which, 3)] + spread[np.minimum(which, 3), None] * rng.normal(size=(300, 2)),
               rng.random((300, 2))).clip(0.01, 0.99)
cand = 0.03 + 0.94 * rng.random((M, 2))

d2 = ((cand[:, None, :] - dem[None, :, :]) ** 2).sum(-1)       # M x n squared distances
S = (d2 <= RADIUS ** 2).astype(float) if OBJ == "cov" else np.exp(-d2 / (2 * RADIUS ** 2))
rj = S.mean(1)                                                 # each site's value on its own
district = (cand[:, 0] > 0.5) + 2 * (cand[:, 1] > 0.5)


def score(sel):
    sel = list(sel)
    if not sel:
        return 0.0
    f = S[sel].max(0).mean()                                   # facility location (coverage when S is 0/1)
    if OBJ == "div":
        f += LAM * sum(np.sqrt(rj[[j for j in sel if district[j] == q]].sum()) for q in range(4))
    return f


def greedy(k):
    sel, vals, gains, evals = [], [], [], 0
    for _ in range(k):
        base = score(sel)
        g = {j: score(sel + [j]) - base for j in range(M) if j not in sel}
        evals += len(g)
        j = max(g, key=g.get)
        sel.append(j); gains.append(g[j]); vals.append(base + g[j])
    return sel, vals, gains, evals


def lazy_greedy(k):                                            # old gains are upper bounds: re-check only the top
    ub, fresh, sel, evals = {j: score([j]) for j in range(M)}, {j: 0 for j in range(M)}, [], M
    for t in range(k):
        while True:
            j = max(ub, key=ub.get)
            if fresh[j] == t:
                sel.append(j); del ub[j]; break
            ub[j] = score(sel + [j]) - score(sel); fresh[j] = t; evals += 1
    return sel, evals


sel, vals, gains, ev_plain = greedy(K)
lsel, ev_lazy = lazy_greedy(K)
rand = np.mean([[score(p[:t + 1]) for t in range(K)] for p in (rng.permutation(M) for _ in range(200))], axis=0)
n_sets = sum(comb(M, t) for t in range(1, K + 1))
best = [None] * K
if n_sets <= 3e5:                                              # brute force: every set of each size
    for t in range(1, K + 1):
        best[t - 1] = max(combinations(range(M), t), key=score)
bound = lambda t: 1 - (1 - 1 / t) ** t

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", width_ratios=[1, 1.1])
served = S[sel].max(0)
ax.scatter(*dem.T, s=6, c=np.where(served > 0.5, "C0", "0.65") if OBJ == "cov" else served, cmap="Blues", vmin=-0.2, vmax=1)
ax.scatter(*cand.T, marker="x", color="0.4", s=25, label="candidate site")
for t, j in enumerate(sel):
    ax.add_patch(plt.Circle(cand[j], RADIUS, fill=False, color="C1", lw=1))
    ax.annotate(str(t + 1), cand[j], xytext=(6, 6), textcoords="offset points", color="C1", weight="bold")
ax.scatter(*cand[sel].T, color="C1", s=45, zorder=3, label="greedy picks, in order")
if best[-1] is not None:
    ax.scatter(*cand[list(best[-1])].T, s=200, facecolors="none", edgecolors="C2", lw=2, label=f"best set of {K}")
if OBJ == "div":
    ax.axvline(0.5, color="0.5", ls="--", lw=1); ax.axhline(0.5, color="0.5", ls="--", lw=1)
ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=f"{OBJ}: greedy score {vals[-1]:.3f}")
ax.legend(fontsize=8, loc="lower left")
ts = np.arange(1, K + 1)
bx.plot(ts, vals, "o-", color="C1", lw=2, label="greedy")
bx.plot(ts, rand, ":", color="0.4", label="random sets (average of 200)")
if best[-1] is not None:
    bv = np.array([score(b) for b in best])
    bx.plot(ts, bv, "o", ms=11, mfc="none", mec="C2", mew=2, label="best set of each size")
    bx.plot(ts, bv * bound(ts), "--", color="C3", label="guarantee (1 - (1 - 1/t)^t) x best")
bx.bar(ts, gains, width=0.4, color="C1", alpha=0.3, label="marginal gain of pick t")
bx.set(xlabel="set size t", ylabel="score", xticks=ts, title="greedy against the best set")
bx.legend(fontsize=8)

print(f"greedy picks {sel}, score {vals[-1]:.4f}; lazy greedy picks {lsel}")
print(f"gain evaluations: greedy {ev_plain}, lazy {ev_lazy}; sets of size <= {K}: {n_sets:,}")
if best[-1] is not None:
    b = score(best[-1])
    print(f"best set {list(best[-1])}, score {b:.4f}: greedy reaches {100 * vals[-1] / b:.1f}% "
          f"(guarantee {100 * bound(K):.1f}%), random sets {100 * rand[-1] / b:.1f}%")
plt.show()
