"""Gaussian process regression: a probability distribution over functions.

Conditions a Gaussian process on a few noisy points, draws functions that agree with them, and
picks the lengthscale by maximising the marginal likelihood.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular

# --- knobs (same as on the page) ---------------------------------------
KERNEL = "rbf"         # rbf, matern32, periodic, linear
LENGTHSCALE = 1.0      # 0.1 to 4
SIGNAL_STD = 1.0       # 0.1 to 2
NOISE_STD = 0.1        # 0.01 to 1
PERIOD = 3.0           # only for the periodic kernel, 0.5 to 6
SAMPLES = 3            # number of sampled functions to draw
SEED = 1

X = np.array([-4.2, -3.6, -2.9, -2.2, -1.5, -0.7, 0.1, 0.8])  # X = Y = np.array([]) shows the prior
Y = np.array([-0.5, -0.8, 0.2, 0.8, -0.1, -0.8, 0.3, 0.9])


def kernel(a, b, ell):
    """Covariance between the function values at all pairs of inputs."""
    d = np.abs(a[:, None] - b[None, :])
    if KERNEL == "rbf":
        return SIGNAL_STD**2 * np.exp(-d**2 / (2 * ell**2))
    if KERNEL == "matern32":
        r = np.sqrt(3) * d / ell
        return SIGNAL_STD**2 * (1 + r) * np.exp(-r)
    if KERNEL == "periodic":
        return SIGNAL_STD**2 * np.exp(-2 * np.sin(np.pi * d / PERIOD) ** 2 / ell**2)
    return SIGNAL_STD**2 * 0.15 * np.outer(a, b) + 0.05  # linear: straight lines


def fit(ell):
    """Cholesky factor L of K + noise, and alpha = (K + noise)^-1 y."""
    L = np.linalg.cholesky(kernel(X, X, ell) + NOISE_STD**2 * np.eye(len(X)))
    alpha = solve_triangular(L.T, solve_triangular(L, Y, lower=True))
    return L, alpha


def posterior(x_new, ell):
    if len(X) == 0:
        return np.zeros(len(x_new)), kernel(x_new, x_new, ell)
    L, alpha = fit(ell)
    K_new = kernel(x_new, X, ell)
    V = solve_triangular(L, K_new.T, lower=True)
    return K_new @ alpha, kernel(x_new, x_new, ell) - V.T @ V  # prior covariance minus what the data explain


def log_marginal_likelihood(ell):
    L, alpha = fit(ell)
    return -Y @ alpha / 2 - np.log(np.diag(L)).sum() - len(X) / 2 * np.log(2 * np.pi)


# --- compute ------------------------------------------------------------
x = np.linspace(-5, 5, 201)
mean, cov = posterior(x, LENGTHSCALE)
sd = np.sqrt(np.maximum(np.diag(cov), 0))
# a correlated Gaussian vector = mean + (square root of the covariance) times independent noise
root = np.linalg.cholesky(cov + 1e-6 * np.eye(len(x)))
curves = mean[:, None] + root @ np.random.default_rng(SEED).normal(size=(len(x), SAMPLES))

ells = np.linspace(0.1, 4, 79)
evidence = np.array([log_marginal_likelihood(l) for l in ells])  # all 0 without data
best = ells[evidence.argmax()]
flat = np.ptp(evidence) < 1e-9          # no data, or a kernel without a lengthscale

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), height_ratios=[1.9, 1], layout="constrained")
for k in (2, 1):
    top.fill_between(x, mean - k * sd, mean + k * sd, color="C0", alpha=0.16, lw=0,
                     label="±1 and ±2 sd" if k == 1 else None)
if SAMPLES:
    top.plot(x, curves, color="C6", lw=1, alpha=0.8, label=["sampled functions"] + [None] * (SAMPLES - 1))
top.plot(x, mean, color="C0", lw=2.8, label="posterior mean")
top.plot(X, Y, "o", color="C1", mec="white", ms=9, label="observations")
top.set(title=f"{KERNEL} kernel, lengthscale {LENGTHSCALE:g}, noise {NOISE_STD:g}", xlabel="x",
        xlim=(-5, 5), ylim=(-3, 3))
top.legend(loc="lower left", ncols=4)

bottom.plot(ells, evidence, color="C2")
bottom.axvline(LENGTHSCALE, color="0.5", ls="--", label=f"current ℓ = {LENGTHSCALE:g}")
if not flat:
    bottom.plot(best, evidence.max(), "o", color="C2", mec="k", ms=9, label=f"best ℓ = {best:.2f}")
bottom.set(title="log marginal likelihood: fit and simplicity in one number", xlabel="lengthscale ℓ",
           ylim=(max(evidence.min(), evidence.max() - 30) - 1, evidence.max() + 2))
bottom.legend(loc="upper right")

print(f"data points               {len(X)}")
if len(X):
    print(f"log marginal likelihood   {log_marginal_likelihood(LENGTHSCALE):.2f} at ℓ = {LENGTHSCALE:g}")
    print(f"                          {evidence[0]:.2f} at ℓ = 0.1, {evidence[-1]:.2f} at ℓ = 4")
    print("best lengthscale          "
          + ("none: ℓ has no effect here" if flat else f"{best:.2f} ({evidence.max():.2f})"))
print(f"max sd (uncertainty)      {sd.max():.2f}")
plt.show()
