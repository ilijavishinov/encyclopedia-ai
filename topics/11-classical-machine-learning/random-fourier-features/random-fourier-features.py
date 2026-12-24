"""Random Fourier features & Nystrom: kernel ridge regression without the n x n kernel matrix.

Approximates an RBF kernel with D random cosine features (Bochner's theorem) or with m landmark points,
fits ridge regression on those features and compares kernel error, test error and cost with the exact fit.
"""
import time

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "rff"   # "rff" (random Fourier features) or "nys" (Nystrom landmarks)
D = 16           # features or landmarks: 2, 4, 8, ..., 256
ELL = 0.5        # kernel length-scale, 0.1 .. 2
N = 200          # training points: 100, 200, 400 or 800
SEED = 1
LAM = 0.1        # ridge penalty
N_SUB = 100      # points used for the kernel-error heat maps

f_true = lambda x: np.sin(1.5 * x) + 0.5 * np.sin(4 * x)
rng = np.random.default_rng(7)
x_all = rng.uniform(-3, 3, 800)
y_all = f_true(x_all) + rng.normal(0, 0.2, 800)
x_test = rng.uniform(-3, 3, 300)
y_test = f_true(x_test) + rng.normal(0, 0.2, 300)
x, y = x_all[:N], y_all[:N]
sub = np.sort(x[:N_SUB])


def rbf(a, b, ell=ELL):
    return np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * ell ** 2))


def rff_map(d, seed, ell=ELL):
    """Bochner: frequencies from the kernel's spectral density N(0, 1/ell^2), random phases."""
    r = np.random.default_rng(seed)
    w, b = r.normal(0, 1 / ell, d), r.uniform(0, 2 * np.pi, d)
    return lambda t: np.sqrt(2 / d) * np.cos(np.outer(t, w) + b)


def nystrom_map(m, seed, pool, ell=ELL):
    """Features L^-1 k_m(x), with L the Cholesky factor of the landmark kernel matrix K_mm."""
    u = np.random.default_rng(seed).choice(pool, size=min(m, len(pool)), replace=False)
    chol = np.linalg.cholesky(rbf(u, u, ell) + 1e-6 * np.eye(len(u)))
    return lambda t: np.linalg.solve(chol, rbf(u, t, ell)).T


def ridge_on_features(phi):
    Z = phi(x)                                         # n x D: the only big matrix
    w = np.linalg.solve(Z.T @ Z + LAM * np.eye(Z.shape[1]), Z.T @ y)
    return lambda t: phi(t) @ w


def ridge_exact():
    alpha = np.linalg.solve(rbf(x, x) + LAM * np.eye(N), y)  # n x n system
    return lambda t: rbf(t, x) @ alpha


def kernel_error(phi):
    Z, K = phi(sub), rbf(sub, sub)
    return np.linalg.norm(Z @ Z.T - K) / np.linalg.norm(K)


rmse = lambda f: np.sqrt(np.mean((f(x_test) - y_test) ** 2))
make = lambda d, s: rff_map(d, 1000 + s) if METHOD == "rff" else nystrom_map(d, 2000 + s, x)

t0 = time.perf_counter()
f_exact = ridge_exact()
t_exact = time.perf_counter() - t0
phi = make(D, SEED)
t0 = time.perf_counter()
f_approx = ridge_on_features(phi)
t_approx = time.perf_counter() - t0

Ds = 2 ** np.arange(1, 9)
curve = {name: [np.mean([kernel_error(mk(d, s)) for s in (1, 2, 3)]) for d in Ds]
         for name, mk in [("random Fourier features", lambda d, s: rff_map(d, 50 + s)),
                          ("Nystrom", lambda d, s: nystrom_map(d, 60 + s, x))]}

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(12, 6.4), layout="constrained")
top = fig.subfigures(2, 1, height_ratios=[1, 1.15])
ax = top[0].subplots(1, 3)
K, Zs = rbf(sub, sub), phi(sub)
for a, M, title, cmap, lim in [(ax[0], K, "exact kernel K", "Blues", (0, 1)),
                               (ax[1], Zs @ Zs.T, "approximation Z Z^T", "Blues", (0, 1)),
                               (ax[2], Zs @ Zs.T - K, "difference (red: too high)", "RdBu_r", (-0.3, 0.3))]:
    a.imshow(M, cmap=cmap, vmin=lim[0], vmax=lim[1])
    a.set_title(title)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
ax2, ax3 = top[1].subplots(1, 2)
grid = np.linspace(-3, 3, 300)
ax2.scatter(x, y, s=6, color="0.6", label="training data")
ax2.plot(grid, f_exact(grid), color="C0", lw=2.2, label="exact kernel ridge")
ax2.plot(grid, f_approx(grid), color="C1", lw=2, ls="--", label=f"ridge on {D} {METHOD} features")
ax2.set(xlabel="x", ylabel="y", title="fits")
ax2.legend(loc="lower left")
for (name, errs), c in zip(curve.items(), ["C1", "C2"]):
    ax3.loglog(Ds, np.maximum(errs, 1e-3), "o-", color=c, label=name)
ax3.loglog(Ds, curve["random Fourier features"][0] * np.sqrt(2 / Ds), ":", color="0.4", label="slope of 1/sqrt(D)")
ax3.set(xlabel="features D or landmarks m", ylabel="relative kernel error", title="error vs number of features")
ax3.legend(loc="lower left")

print(f"relative kernel error ({METHOD}, D={D}): {kernel_error(phi):.3f}")
print(f"test RMSE: exact {rmse(f_exact):.3f}, approximation {rmse(f_approx):.3f}")
print(f"time: exact {1000 * t_exact:.1f} ms (n^3/3 = {N ** 3 / 3:.2e} ops), "
      f"approximation {1000 * t_approx:.1f} ms (nD^2 = {N * D * D:.2e} ops)")
for name, errs in curve.items():
    print(f"{name:>24}: " + "  ".join(f"{e:.3f}" for e in errs))
plt.show()
