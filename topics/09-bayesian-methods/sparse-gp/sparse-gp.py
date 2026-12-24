"""Sparse Gaussian processes: m inducing points stand in for n data points (VFE, FITC and SoR).

Fits n noisy points with an RBF kernel exactly (n^3 work) and through m inducing inputs (n m^2 work), optimises
the inducing inputs on the sparse objective, and compares means, error bands and the objectives.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

# --- knobs (same as on the page) ---------------------------------------
N = 1000           # data points, 200 .. 3000
M = 15             # inducing points, 2 .. 40
METHOD = "vfe"     # "vfe" (variational bound), "fitc" or "sor" (subset of regressors)
PLACE = "data"     # starting inducing inputs: "data" (random data points), "even" or "left"
STEPS = 150        # optimiser iterations for the inducing inputs (0 = keep the start)
SEED = 1

SF2, ELL, SN, GAP = 1.0, 0.7, 0.4, (6.0, 7.5)          # kernel fixed at values that suit the data
rng = np.random.default_rng(SEED)
u = rng.uniform(0, 10 - (GAP[1] - GAP[0]), N)
x = np.where(u < GAP[0], u, u + GAP[1] - GAP[0])           # no data between 6 and 7.5
f_true = lambda t: np.sin(1.2 * t) + 0.5 * np.sin(3.1 * t + 0.4)
y = f_true(x) + SN * rng.normal(size=N)
xt = np.linspace(0, 10, 161)
k = lambda a, b: SF2 * np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * ELL ** 2))


def sparse(z, pred=False):
    """Objective (and predictions) of the sparse GP, using only m x m factorisations."""
    Luu = np.linalg.cholesky(k(z, z) + 1e-6 * np.eye(len(z)))
    V = solve_triangular(Luu, k(z, x), lower=True)          # m x n, so that Q_ff = V^T V
    miss = np.maximum(0, SF2 - (V ** 2).sum(0))              # diag(K_ff - Q_ff): variance the inducing points miss
    D = SN ** 2 + (miss if METHOD == "fitc" else np.zeros(N))   # FITC puts it back as extra noise
    B = np.eye(len(z)) + (V / D) @ V.T
    LB = np.linalg.cholesky(B)
    c = solve_triangular(LB, (V / D) @ y, lower=True)
    logdet = np.log(D).sum() + 2 * np.log(np.diag(LB)).sum()
    logml = -0.5 * logdet - 0.5 * ((y ** 2 / D).sum() - c @ c) - 0.5 * N * np.log(2 * np.pi)
    obj = logml - miss.sum() / (2 * SN ** 2) if METHOD == "vfe" else logml   # VFE: minus the trace term
    if not pred:
        return obj
    W = solve_triangular(Luu, k(z, xt), lower=True)
    T = solve_triangular(LB, W, lower=True)
    mu = W.T @ solve_triangular(LB.T, c, lower=False)
    var = (T ** 2).sum(0) + (0 if METHOD == "sor" else SF2 - (W ** 2).sum(0))   # SoR drops k** - q**
    return obj, mu, np.sqrt(np.maximum(var, 1e-12))


# exact GP: the O(n^3) factorisation
t0 = time.perf_counter()
cf = cho_factor(k(x, x) + SN ** 2 * np.eye(N), lower=True)
alpha = cho_solve(cf, y)
Ks = k(x, xt)
mu_ex = Ks.T @ alpha
sd_ex = np.sqrt(np.maximum(SF2 - (solve_triangular(cf[0], Ks, lower=True) ** 2).sum(0), 1e-12))
logml_ex = -0.5 * y @ alpha - np.log(np.diag(cf[0])).sum() - 0.5 * N * np.log(2 * np.pi)
t_exact = time.perf_counter() - t0

z0 = {"data": np.sort(rng.choice(x, M, replace=False)), "even": (np.arange(M) + 0.5) * 10 / M,
      "left": 0.3 + np.linspace(0, 1.2, M)}[PLACE]
obj0, mu0, sd0 = sparse(z0, pred=True)
z1 = z0
if STEPS:   # maximise the objective over the inducing inputs (finite-difference gradients)
    z1 = minimize(lambda z: -sparse(z), z0, method="L-BFGS-B", bounds=[(-0.5, 10.5)] * M,
                  options=dict(maxiter=STEPS)).x
t0 = time.perf_counter()
obj1, mu1, sd1 = sparse(z1, pred=True)
t_sparse = time.perf_counter() - t0

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, layout="constrained")
for ax, z, mu, sd, obj, name in [(axes[0], z0, mu0, sd0, obj0, "start"), (axes[1], z1, mu1, sd1, obj1, "optimised")]:
    ax.axvspan(*GAP, color="0.92")
    ax.scatter(x, y, s=3, color="0.6", alpha=0.4, label="data")
    ax.plot(xt, f_true(xt), "k:", lw=1, label="true function")
    ax.fill_between(xt, mu - 2 * sd, mu + 2 * sd, color="C0", alpha=0.25)
    ax.plot(xt, mu, color="C0", lw=2, label=f"{METHOD.upper()} mean ± 2 sd")
    ax.plot(xt, mu_ex, "--", color="C1", lw=1.5, label="exact GP mean ± 2 sd")
    ax.plot(xt, mu_ex - 2 * sd_ex, ":", color="C1"); ax.plot(xt, mu_ex + 2 * sd_ex, ":", color="C1")
    ax.plot(z, np.full_like(z, -2.55), "^", color="C6", ms=8, label="inducing inputs")
    ax.set(ylim=(-2.8, 2.6), ylabel="y",
           title=f"{name}: objective {obj:.1f} (exact log marginal likelihood {logml_ex:.1f}), "
                 f"mean RMSE vs exact {np.sqrt(np.mean((mu - mu_ex) ** 2)):.3f}")
axes[0].legend(loc="upper left", fontsize=8, ncol=3)
axes[1].set_xlabel("x")

inside = (xt > GAP[0]) & (xt < GAP[1])
print(f"exact GP: log marginal likelihood {logml_ex:.1f}, {t_exact * 1e3:.0f} ms, work n^3/3 = {N ** 3 / 3:.3g}")
print(f"{METHOD.upper()} m={M}: objective {obj0:.1f} at the start, {obj1:.1f} optimised, "
      f"{t_sparse * 1e3:.1f} ms, work n m^2 = {N * M * M:.3g}")
print(f"mean RMSE vs exact {np.sqrt(np.mean((mu1 - mu_ex) ** 2)):.3f}; "
      f"band width in the gap, sparse / exact {sd1[inside].mean() / sd_ex[inside].mean():.2f}")
plt.show()
