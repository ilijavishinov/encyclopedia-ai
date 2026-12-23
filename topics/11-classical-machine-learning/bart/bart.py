"""BART: Bayesian additive regression trees, fitted by Bayesian backfitting.

A sum of small trees with a prior that keeps each tree weak; an MCMC sampler grows and prunes one tree at a time
against the residual of the others. Compares the posterior mean and 90% band with a gradient-boosting fit.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "wave"   # "wave" (sin 2 pi x), "step" or "bump"
M_TREES = 50        # number of trees, 1 .. 200
BETA = 2.0          # depth prior: a node at depth d splits with prob 0.95 (1 + d)^-BETA, 0.5 .. 4
K = 2.0             # leaf shrinkage, 1 .. 5
N = 100             # data points
SIGMA = 0.3         # noise
ITERS = 1000        # sweeps
BURN = 200          # burn-in sweeps
ALPHA, NU, Q = 0.95, 3, 0.9
SEED = 1

f_true = {"wave": lambda x: np.sin(2 * np.pi * x), "step": lambda x: np.where(x < 0.4, -0.5, np.where(x < 0.7, 1, 0.2)),
          "bump": lambda x: 1.5 * np.exp(-(((x - 0.5) / 0.08) ** 2))}[FUNCTION]
rng = np.random.default_rng(SEED)
x = rng.random(N)
y = f_true(x) + SIGMA * rng.normal(size=N)
lo, hi = y.min(), y.max()
ys = (y - lo) / (hi - lo) - 0.5                       # BART rescales y to [-0.5, 0.5]
grid = (np.arange(120) + 0.5) / 120

# A tree node covers grid cells a .. b-1 (cell = floor(100 x)); an inner node has a cut j (a < j < b).
# In one dimension a node's data points are simply those whose cell lies in [a, b).
cell, gcell = np.floor(100 * x).astype(int), np.floor(100 * grid).astype(int)


def leaf(a, b, d, mu=0.0):
    return {"a": a, "b": b, "d": d, "mu": mu, "kids": None}


def ncut(nd):
    return nd["b"] - nd["a"] - 1


def psplit(nd):
    return ALPHA * (1 + nd["d"]) ** -BETA if ncut(nd) > 0 else 0.0


def nodes(nd):
    return [nd] + [m for c in nd["kids"] or [] for m in nodes(c)]


def inside(nd, c=None):
    c = cell if c is None else c
    return (c >= nd["a"]) & (c < nd["b"])


def loglik(n, s, s2, sm2):
    """Log marginal likelihood of a leaf's residuals with its value integrated out (up to cancelling terms)."""
    return -0.5 * np.log(1 + n * sm2 / s2) + sm2 * s * s / (2 * s2 * (s2 + n * sm2))


def update_tree(T, res, s2, sm2):
    """One grow-or-prune Metropolis-Hastings step, then fresh leaf values; returns the tree's predictions."""
    alln = nodes(T)
    leaves = [n for n in alln if not n["kids"]]
    nogs = [n for n in alln if n["kids"] and not n["kids"][0]["kids"] and not n["kids"][1]["kids"]]
    st = lambda nd: (inside(nd).sum(), res[inside(nd)].sum())
    if not T["kids"] or rng.random() < 0.5:                         # grow a random leaf at a random cut
        G = [l for l in leaves if ncut(l) > 0]
        e = G[rng.integers(len(G))]
        j = e["a"] + 1 + rng.integers(ncut(e))
        L1, R1 = leaf(e["a"], j, e["d"] + 1), leaf(j, e["b"], e["d"] + 1)
        (nl, sl), (nr, sr) = st(L1), st(R1)
        par_nog = "par" in e and all(not c["kids"] for c in e["par"]["kids"])
        lr = loglik(nl, sl, s2, sm2) + loglik(nr, sr, s2, sm2) - loglik(nl + nr, sl + sr, s2, sm2)
        pr = np.log(psplit(e)) + np.log(1 - psplit(L1)) + np.log(1 - psplit(R1)) - np.log(1 - psplit(e))
        tr = np.log(0.5 * len(G)) - np.log((0.5 if T["kids"] else 1.0) * (len(nogs) - par_nog + 1))
        if np.log(rng.random()) < lr + pr + tr:
            e["j"], e["kids"], L1["par"], R1["par"] = j, [L1, R1], e, e
    elif nogs:                                                      # prune two sibling leaves
        e = nogs[rng.integers(len(nogs))]
        (nl, sl), (nr, sr) = st(e["kids"][0]), st(e["kids"][1])
        g_after = sum(ncut(l) > 0 for l in leaves) - sum(ncut(c) > 0 for c in e["kids"]) + 1
        lr = loglik(nl + nr, sl + sr, s2, sm2) - loglik(nl, sl, s2, sm2) - loglik(nr, sr, s2, sm2)
        pr = np.log(1 - psplit(e)) - np.log(psplit(e)) - sum(np.log(1 - psplit(c)) for c in e["kids"])
        tr = np.log((1.0 if e is T else 0.5) * len(nogs)) - np.log(0.5 * g_after)
        if np.log(rng.random()) < lr + pr + tr:
            e["kids"] = None
    pred = np.zeros(N)
    for l in (n for n in nodes(T) if not n["kids"]):                # leaf values: shrunk average residual + noise
        m = inside(l)
        den = s2 + m.sum() * sm2
        l["mu"] = sm2 * res[m].sum() / den + np.sqrt(s2 * sm2 / den) * rng.normal()
        pred[m] = l["mu"]
    return pred


def evaluate(T, c):
    out = np.zeros(len(c))
    for l in (n for n in nodes(T) if not n["kids"]):
        out[inside(l, c)] = l["mu"]
    return out


# --- Bayesian backfitting -------------------------------------------------
sm2 = (0.5 / (K * np.sqrt(M_TREES))) ** 2
lam = ys.var(ddof=1) * chi2.ppf(1 - Q, NU) / NU                       # P(sigma < sd(y)) = Q under the prior
trees = [leaf(0, 100, 0, ys.mean() / M_TREES) for _ in range(M_TREES)]
preds = np.full((M_TREES, N), ys.mean() / M_TREES)
fit, s2 = preds.sum(0), ys.var(ddof=1)
draws, sig = [], []
for it in range(ITERS):
    for j, T in enumerate(trees):
        new = update_tree(T, ys - fit + preds[j], s2, sm2)
        fit += new - preds[j]
        preds[j] = new
    s2 = (NU * lam + ((ys - fit) ** 2).sum()) / (2 * rng.gamma((NU + N) / 2, 1))   # inverse-gamma draw
    sig.append(np.sqrt(s2) * (hi - lo))
    if it >= BURN and it % 2 == 1:
        draws.append((sum(evaluate(T, gcell) for T in trees) + 0.5) * (hi - lo) + lo)
draws = np.array(draws)


def boost(rounds=100, lr=0.1):
    """Gradient boosting with depth-2 regression trees (squared error), for comparison."""
    def stump(idx, r, depth):
        best = (np.inf, None)
        xs = np.sort(np.unique(x[idx]))
        for t in (xs[:-1] + xs[1:]) / 2:
            l, rr = idx[x[idx] < t], idx[x[idx] >= t]
            if min(len(l), len(rr)) >= 3:
                sse = ((r[l] - r[l].mean()) ** 2).sum() + ((r[rr] - r[rr].mean()) ** 2).sum()
                best = min(best, (sse, t), key=lambda b: b[0])
        if depth == 0 or best[1] is None:
            v = r[idx].mean()
            return lambda q: np.full(len(q), v)
        t = best[1]
        L_, R_ = stump(idx[x[idx] < t], r, depth - 1), stump(idx[x[idx] >= t], r, depth - 1)
        return lambda q: np.where(q < t, L_(q), R_(q))
    F, Fg = np.full(N, y.mean()), np.full(len(grid), y.mean())
    for _ in range(rounds):
        h = stump(np.arange(N), y - F, 2)
        F, Fg = F + lr * h(x), Fg + lr * h(grid)
    return Fg


gb = boost()
mean, band = draws.mean(0), np.quantile(draws, [0.05, 0.95], axis=0)
truth = f_true(grid)
rmse = lambda g: np.sqrt(np.mean((g - truth) ** 2))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", gridspec_kw={"width_ratios": [2, 1]})
ax.fill_between(grid, band[0], band[1], color="C0", alpha=0.2, label="90% credible band")
ax.plot(grid, draws[:: len(draws) // 10].T, color="C0", lw=0.6, alpha=0.5)
ax.plot(grid, mean, color="C0", lw=2.5, label="BART posterior mean")
ax.plot(grid, gb, color="C1", lw=2, label="gradient boosting")
ax.plot(grid, truth, "k--", lw=1.4, label="true f")
ax.scatter(x, y, s=10, color="0.5")
ax.set(xlabel="x", ylabel="y", title=f"{M_TREES} trees, beta = {BETA}, k = {K}")
ax.legend(fontsize=8)
bx.plot(sig, color="C6", lw=0.8)
bx.axvspan(0, BURN, color="0.9")
bx.axhline(SIGMA, color="k", ls="--")
bx.set(xlabel="MCMC sweep", ylabel="sigma draw", title="trace of sigma")

print(f"error vs true f: BART {rmse(mean):.3f}, boosting {rmse(gb):.3f}")
print(f"90% band covers true f at {np.mean((truth >= band[0]) & (truth <= band[1])):.0%} of the grid")
print(f"posterior mean sigma {np.mean(sig[BURN:]):.3f} (true {SIGMA})")
print(f"leaves per tree (final) {np.mean([sum(not n['kids'] for n in nodes(T)) for T in trees]):.2f}")
plt.show()
