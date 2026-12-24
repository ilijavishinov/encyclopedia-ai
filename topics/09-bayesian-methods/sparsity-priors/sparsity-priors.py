"""Sparsity priors: spike-and-slab, Laplace (Bayesian lasso) and horseshoe on a sparse regression.

Top: the exact posterior mean of one coefficient seen with unit noise (orthogonal design, standard-error units).
Below: a Gibbs sampler fits 30 coefficients, of which only the first K are real; sigma is unknown.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
PRIOR = "horseshoe"   # "horseshoe", "spike-and-slab", "laplace", "ridge"
DESIGN = "orthogonal"  # "orthogonal", "random", "near-copy" (x30 = x1 + a little noise)
K = 5                 # true signals (1 ... 10)
SIGMA = 1.0           # noise sd (0.5 ... 3)
TAU = 0.2             # global scale in standard errors (0.05 ... 2)
W = 0.2               # spike-and-slab prior inclusion probability (0.05 ... 0.5)
SEED = 2

N, P, C_SLAB, ITERS, BURN = 60, 30, 10.0, 3000, 500
rng = np.random.default_rng(SEED)

# --- data: standardised predictors (x'x = n), the first K coefficients are real -------------
X = rng.standard_normal((N, P))
if DESIGN == "near-copy":
    X[:, -1] = X[:, 0] + 0.33 * X[:, -1]
X -= X.mean(0)
if DESIGN == "orthogonal":
    X = np.linalg.qr(X)[0]          # orthonormal, still centred
X *= np.sqrt(N) / np.linalg.norm(X, axis=0)
beta_true = np.array([2 * 0.72 ** j * (-1) ** j if j < K else 0.0 for j in range(P)])
eps = rng.standard_normal(N)
y = X @ beta_true + SIGMA * (eps - eps.mean())
XtX, Xty, yty = X.T @ X, X.T @ y, y @ y
b_ls = np.linalg.solve(XtX, Xty)
s2_ls = np.sum((y - X @ b_ls) ** 2) / (N - P)
se = np.sqrt(s2_ls * np.diag(np.linalg.inv(XtX)))


def shrink_curve(prior, z):
    """E[theta | z] for z ~ N(theta, 1) and the prior with scale TAU (or W, C_SLAB)."""
    if prior == "ridge":
        return z * TAU**2 / (1 + TAU**2)
    if prior == "spike-and-slab":
        c2 = C_SLAB**2
        log_odds = np.log(W / (1 - W)) - 0.5 * np.log(1 + c2) - z**2 / (2 * (1 + c2)) + z**2 / 2
        return z * c2 / (1 + c2) / (1 + np.exp(-log_odds))
    if prior == "laplace":   # mixture of two truncated normals, weights in logs to avoid overflow
        a = 1 / TAU
        mp, mm = z - a, z + a
        lwp, lwm = -a * z + norm.logcdf(mp), a * z + norm.logcdf(-mm)
        top = np.maximum(lwp, lwm)
        wp, wm = np.exp(lwp - top), np.exp(lwm - top)
        ep = mp + np.exp(norm.logpdf(mp) - norm.logcdf(mp))
        em = mm - np.exp(norm.logpdf(mm) - norm.logcdf(-mm))
        return (wp * ep + wm * em) / (wp + wm)
    # horseshoe: lambda = tan(pi u / 2) turns the half-Cauchy into u ~ Uniform(0, 1)
    lam = np.tan(np.pi * (np.arange(2000) + 0.5) / 2000 / 2)
    v = 1 + lam[None, :] ** 2 * TAU**2
    dens = np.exp(-np.asarray(z)[:, None] ** 2 / (2 * v)) / np.sqrt(v)
    return z * (dens * (1 - 1 / v)).sum(1) / dens.sum(1)


def gibbs(prior):
    """Returns the kept draws of beta, sigma and the mean share kept (1 - kappa, or P(included))."""
    beta, s2 = b_ls.copy(), s2_ls
    lam2, nu, s_mix = np.ones(P), np.ones(P), np.ones(P)
    draws, sigmas, keep = [], [], np.zeros(P)
    c2 = C_SLAB**2 / N                                   # slab variance / sigma^2, in data units
    for it in range(ITERS):
        if prior == "spike-and-slab":                    # one coefficient at a time, in or out
            incl = np.zeros(P)
            for j in range(P):
                r_j = Xty[j] - XtX[j] @ beta + XtX[j, j] * beta[j]
                prec = XtX[j, j] + 1 / c2
                m, v = r_j / prec, s2 / prec
                log_odds = np.log(W / (1 - W)) + 0.5 * np.log(v / (s2 * c2)) + m * m / (2 * v)
                incl[j] = rng.random() < 1 / (1 + np.exp(-log_odds))
                beta[j] = m + np.sqrt(v) * rng.standard_normal() if incl[j] else 0.0
            rss = yty - 2 * beta @ Xty + beta @ XtX @ beta
            s2 = (rss + np.sum(beta**2) / c2) / 2 / rng.gamma((N + incl.sum()) / 2)
            kept = incl
        else:                                            # all coefficients jointly, given their scales
            dv = {"horseshoe": lam2 * TAU**2, "laplace": s_mix, "ridge": np.full(P, TAU**2)}[prior] / N
            A = XtX + np.diag(1 / dv)
            Lc = np.linalg.cholesky(A)
            beta = np.linalg.solve(A, Xty) + np.sqrt(s2) * np.linalg.solve(Lc.T, rng.standard_normal(P))
            rss = yty - 2 * beta @ Xty + beta @ XtX @ beta
            s2 = (rss + np.sum(beta**2 / dv)) / 2 / rng.gamma((N + P) / 2)
            theta2 = beta**2 * N / s2                     # coefficients in standard-error units
            if prior == "horseshoe":                     # auxiliary-variable sampler (Makalic & Schmidt)
                lam2 = (1 / nu + theta2 / (2 * TAU**2)) / rng.gamma(1.0, size=P)
                nu = (1 + 1 / lam2) / rng.gamma(1.0, size=P)
            if prior == "laplace":                       # 1/s ~ inverse Gaussian (Park & Casella)
                s_mix = 1 / rng.wald((1 / TAU) / np.maximum(np.sqrt(theta2), 1e-9), 1 / TAU**2)
            kept = 1 - 1 / (1 + N * dv)
        if it >= BURN:
            draws.append(beta.copy()); sigmas.append(np.sqrt(s2)); keep += kept
    return np.array(draws), np.mean(sigmas), keep / (ITERS - BURN)


draws, sigma_hat, share = gibbs(PRIOR)
post_mean = draws.mean(0)
lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)

# --- draw ---------------------------------------------------------------
zs = np.linspace(0, 12, 121)
fig, ax = plt.subplots(3, 1, figsize=(8, 8.6), layout="constrained", height_ratios=[1.3, 1, 0.7])
ax[0].plot(zs, zs, "--", color="0.6", lw=1, label="no shrinkage")
for name, c in [("ridge", "C6"), ("laplace", "C3"), ("spike-and-slab", "C4"), ("horseshoe", "C0")]:
    ax[0].plot(zs, shrink_curve(name, zs), c, lw=3 if name == PRIOR else 1.3, label=name)
z_ls = b_ls / se
ax[0].plot(np.abs(z_ls), np.sign(z_ls) * post_mean / se, "o", color="k", ms=4, label="fitted coefficients")
ax[0].set(xlim=(0, 12), ylim=(-0.3, 12), xlabel="least-squares estimate |z| (standard errors)",
          ylabel="posterior mean", title=f"Shrinkage curves (tau = {TAU}, w = {W})")
ax[0].legend(fontsize=8, ncol=2)
j = np.arange(1, P + 1)
ax[1].axvspan(0.5, K + 0.5, color="0.6", alpha=0.15)
ax[1].vlines(j, lo, hi, color="C0", lw=2.4, label="90% interval")
ax[1].plot(j, post_mean, "o", color="C0", ms=4, label="posterior mean")
ax[1].plot(j, beta_true, "o", mfc="none", color="k", ms=7, label="true value")
ax[1].plot(j + 0.28, b_ls, "x", color="0.6", label="least squares")
ax[1].axhline(0, color="0.6", lw=1)
ax[1].set(ylabel="coefficient", title=f"{PRIOR} fit ({DESIGN} predictors, sigma = {SIGMA})")
ax[1].legend(fontsize=8, ncol=4)
ax[2].bar(j, share, color=["C2" if i < K else "C3" for i in range(P)])
ax[2].axhline(0.5, color="0.6", ls="--", lw=1)
ax[2].set(xlabel="coefficient j", ylabel="P(included)" if PRIOR == "spike-and-slab" else "1 - kappa", ylim=(0, 1.05))

rmse = lambda b: np.sqrt(np.mean((b - beta_true) ** 2))
print("share of the estimate kept at z = 2, 3, 10 (horseshoe):",
      np.round(shrink_curve("horseshoe", np.array([2.0, 3.0, 10.0])) / [2, 3, 10], 3))
print("Laplace curve below the diagonal at z = 6, 10:", np.round([6 - shrink_curve("laplace", 6.0),
                                                                  10 - shrink_curve("laplace", 10.0)], 2))
print(f"least-squares z of the real signals: {np.round(z_ls[:K], 1)}")
print(f"{PRIOR}: share kept for the real signals {np.round(share[:K], 2)}, largest null {share[K:].max():.2f}")
print(f"selected: {np.sum(share[:K] > 0.5)} of {K} real, {np.sum(share[K:] > 0.5)} false alarms")
print(f"RMSE posterior mean {rmse(post_mean):.3f} vs least squares {rmse(b_ls):.3f}; sigma estimate {sigma_hat:.2f}")
plt.show()
