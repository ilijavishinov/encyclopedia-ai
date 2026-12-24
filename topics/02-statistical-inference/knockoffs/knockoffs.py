"""Model-X knockoffs: variable selection with a false discovery rate guarantee, compared with BH.

Simulates correlated Gaussian features, builds equicorrelated Gaussian knockoffs, fits one lasso on [X, X~],
selects with the knockoff+ threshold, and repeats the experiment to estimate FDR and power for knockoffs and for
Benjamini-Hochberg on least-squares p-values. NumPy's random numbers differ from the page's, so single data sets
differ from the lab; the averages over repetitions agree within a few points.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
P = 100          # features (rows n = 3P), 30 .. 150
K = 20           # true signals, 0 .. 40
RHO = 0.3        # AR(1) correlation between neighbouring features, 0 .. 0.9
AMP = 4.0        # signal amplitude: coefficients are +-AMP / sqrt(n), 0 .. 10
Q = 0.1          # target FDR, 0.05 .. 0.3
REPS = 100       # repetitions for the FDR / power estimate
SEED = 1


def ar1_inverse(p, rho):
    """The inverse of the AR(1) correlation matrix is tridiagonal."""
    c = 1 / (1 - rho ** 2)
    si = np.diag(np.r_[1, np.full(p - 2, 1 + rho ** 2), 1] * c) if p > 1 else np.eye(1)
    i = np.arange(p - 1)
    si[i, i + 1] = si[i + 1, i] = -c * rho
    return si


def lasso(z, y, lam, sweeps=200):
    """Coordinate descent for (1/2n)|y - z b|^2 + lam |b|_1, on the Gram matrix."""
    n = len(y)
    g, zy = z.T @ z / n, z.T @ y / n
    b = np.zeros(z.shape[1])
    for _ in range(sweeps):
        biggest = 0.0
        for a in range(len(b)):
            r = zy[a] - g[a] @ b + g[a, a] * b[a]
            new = np.sign(r) * max(0.0, abs(r) - lam) / g[a, a]
            biggest, b[a] = max(biggest, abs(new - b[a])), new
        if biggest < 1e-7:
            break
    return b


def knockoff_plus(w, q):
    """Smallest t with (1 + #{W <= -t}) / #{W >= t} <= q (infinite: select nothing)."""
    for t in np.sort(np.abs(w[w != 0])):
        if (1 + np.sum(w <= -t)) / max(1, np.sum(w >= t)) <= q:
            return t
    return np.inf


def bh(pv, q):
    order = np.argsort(pv)
    ok = np.nonzero(pv[order] <= q * np.arange(1, len(pv) + 1) / len(pv))[0]
    return order[: ok[-1] + 1] if len(ok) else np.array([], int)


def experiment(rng):
    n, s = 3 * P, min(1.0, 2 * (1 - RHO) / (1 + RHO))   # equicorrelated s <= 2 * lambda_min(Sigma)
    x = np.zeros((n, P))
    x[:, 0] = rng.standard_normal(n)
    for j in range(1, P):
        x[:, j] = RHO * x[:, j - 1] + np.sqrt(1 - RHO ** 2) * rng.standard_normal(n)
    signals = rng.permutation(P)[:K]
    beta = np.zeros(P)
    beta[signals] = rng.choice([-1, 1], K) * AMP / np.sqrt(n)
    y = x @ beta + rng.standard_normal(n)
    si = ar1_inverse(P, RHO)
    chol = np.linalg.cholesky(2 * s * np.eye(P) - s * s * si + 1e-9 * np.eye(P))
    xk = x - s * x @ si + rng.standard_normal((n, P)) @ chol.T          # X~ | X ~ N(X - X S^-1 D, 2D - D S^-1 D)
    b = lasso(np.hstack([x, xk]), y, 0.5 * np.sqrt(2 * np.log(2 * P) / n))
    w = np.abs(b[:P]) - np.abs(b[P:])
    t = knockoff_plus(w, Q)
    sel_k = np.nonzero(w >= t)[0]
    coef, rss, *_ = np.linalg.lstsq(x, y, rcond=None)                    # least squares and its t-tests
    se = np.sqrt(rss[0] / (n - P) * np.diag(np.linalg.inv(x.T @ x)))
    sel_b = bh(2 * stats.t.sf(np.abs(coef / se), n - P), Q)
    truth = np.isin(np.arange(P), signals)

    def score(sel):
        tp = truth[sel].sum()
        return (len(sel) - tp) / max(1, len(sel)), tp / K if K else np.nan, len(sel), tp
    return dict(w=w, t=t, truth=truth, sel_k=sel_k, s=s, ko=score(sel_k), bh=score(sel_b))


rng = np.random.default_rng(SEED)
first = experiment(rng)
runs = [first] + [experiment(rng) for _ in range(REPS - 1)]
fdr = [np.mean([r[m][0] for r in runs]) for m in ("ko", "bh")]
power = [np.nanmean([r[m][1] for r in runs]) for m in ("ko", "bh")]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", gridspec_kw={"width_ratios": [2, 1]})
w, tr = first["w"], first["truth"]
j = np.arange(1, P + 1)
ax1.vlines(j, 0, w, color=np.where(tr, "C1", "C0"), lw=1.4)
ax1.scatter(j[tr], w[tr], color="C1", s=14, label="true signal", zorder=3)
ax1.scatter(j[~tr], w[~tr], color="C0", s=10, label="null feature", zorder=3)
ax1.scatter(first["sel_k"] + 1, w[first["sel_k"]], s=70, facecolors="none", edgecolors="C2", label="selected")
if np.isfinite(first["t"]):
    ax1.axhline(first["t"], color="C2", ls="--", label=f"threshold T = {first['t']:.3f}")
    ax1.axhline(-first["t"], color="C3", ls=":", label="−T (mirror count)")
ax1.axhline(0, color="0.6", lw=1)
ax1.set(xlabel="feature j", ylabel="W_j = |b_j| − |b̃_j|", title="One data set: knockoff statistics")
ax1.legend(fontsize=8, ncol=2)
x0 = np.array([0, 1])
ax2.bar(x0 - 0.18, [fdr[0], power[0]], 0.34, color="C2", label="knockoffs (knockoff+)")
ax2.bar(x0 + 0.18, [fdr[1], power[1]], 0.34, color="C6", label="BH on OLS p-values")
ax2.axhline(Q, color="C3", ls="--", lw=1.2, label=f"target q = {Q}")
ax2.set(xticks=x0, xticklabels=["FDR", "power"], ylim=(0, 1), title=f"Average over {REPS} data sets")
ax2.legend(fontsize=8)

print(f"knockoff strength s = {first['s']:.2f}")
for name, m in (("knockoffs", "ko"), ("BH", "bh")):
    fdp, pw, r, tp = first[m]
    print(f"{name:9s} first data set: {r} selected, {tp} true (FDP {fdp:.0%}); "
          f"over {REPS}: FDR {fdr[m == 'bh']:.1%}, power {power[m == 'bh']:.1%}")
plt.show()
