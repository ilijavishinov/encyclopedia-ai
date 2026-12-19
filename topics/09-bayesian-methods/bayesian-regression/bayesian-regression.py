"""Bayesian linear regression: a whole distribution of curves.

Computes the exact posterior over the weights of a polynomial, its predictive band and sampled
curves, and the log evidence, which compares polynomial degrees without a validation set.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DEGREE = 3         # polynomial degree, 0 to 8
LOG10_ALPHA = -0.5  # prior precision alpha = 10^this, -3 to 2
SIGMA = 0.2        # noise level assumed by the model (1/sqrt(beta)), 0.05 to 1
POINTS = 12        # number of data points, 0 shows the prior
SEED = 7

alpha, beta = 10**LOG10_ALPHA, 1 / SIGMA**2
rng = np.random.default_rng(SEED)


def truth(x):
    return 0.5 * x**3 - 0.8 * x + 0.2


def make_data(n):
    x = rng.uniform(-1.4, 1.4, n)
    return x, truth(x) + rng.normal(0, 0.2, n)


def features(x, degree):
    return np.vander(x, degree + 1, increasing=True)  # columns 1, x, x², ...


def posterior(x, y, degree):
    """Mean and covariance of the weights, and the log evidence log p(y | degree)."""
    Phi = features(x, degree)
    precision = alpha * np.eye(degree + 1) + beta * Phi.T @ Phi  # prior information + information in the data
    S = np.linalg.inv(precision)
    m = beta * S @ Phi.T @ y
    misfit = beta / 2 * np.sum((y - Phi @ m) ** 2) + alpha / 2 * m @ m
    evidence = ((degree + 1) / 2 * np.log(alpha) + len(x) / 2 * np.log(beta) - misfit
                - np.linalg.slogdet(precision)[1] / 2 - len(x) / 2 * np.log(2 * np.pi))
    return m, S, evidence


# --- compute ------------------------------------------------------------
x, y = make_data(POINTS)
m, S, evidence = posterior(x, y, DEGREE)
weights = rng.multivariate_normal(m, S, size=12)

grid = np.linspace(-1.6, 1.6, 200)
Phi = features(grid, DEGREE)
mean = Phi @ m
sd = np.sqrt(1 / beta + np.einsum("ij,jk,ik->i", Phi, S, Phi))  # noise + uncertainty about the weights

degrees = np.arange(9)
by_degree = np.array([posterior(x, y, d)[2] for d in degrees])
# how often does each degree win if we collect new data? (200 fresh data sets)
datasets = [make_data(POINTS) for _ in range(200)]
winners = [np.argmax([posterior(*data, d)[2] for d in degrees]) for data in datasets]
wins = np.bincount(winners, minlength=9) / 200

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["evidence", "weights"]], figsize=(9, 8),
                             height_ratios=[1.5, 1], layout="constrained")
a = ax["fit"]
a.fill_between(grid, mean - 2 * sd, mean + 2 * sd, color="C0", alpha=0.15, lw=0, label="±2 sd predictive band")
a.plot(grid, Phi @ weights.T, color="C3", lw=1, alpha=0.6, label=["curves from the posterior"] + [None] * 11)
a.plot(grid, truth(grid), "--", color="C2", label="truth")
a.plot(grid, mean, color="C0", lw=2.6, label="posterior mean")
a.plot(x, y, "o", color="C1", mec="white", ms=8, label="data")
a.set(title=f"degree {DEGREE}, α = {alpha:.3g}, σ = {SIGMA:g}", xlabel="x", ylabel="y",
      xlim=(-1.6, 1.6), ylim=(-2, 2))
a.legend(loc="upper center", ncols=3)

a = ax["evidence"]
a.plot(degrees, by_degree, "o-", color="C6")
a.plot(DEGREE, by_degree[DEGREE], "o", color="C6", mec="k", ms=10, label="current degree")
a.set(title="log evidence of every degree (higher = better)", xlabel="polynomial degree")
a.legend(loc="best")

a = ax["weights"]
if DEGREE == 0:
    a.text(0.5, 0.5, "degree 0 has only one weight", ha="center", transform=a.transAxes)
else:                                  # ellipses: the unit circle stretched by the square root of S
    angle = np.linspace(0, 2 * np.pi, 200)
    circle = np.array([np.cos(angle), np.sin(angle)])
    a.plot(*(2 / np.sqrt(alpha) * circle), "--", color="0.5", label="prior, 2 sd")
    for k in (1, 2):
        ellipse = m[:2, None] + k * np.linalg.cholesky(S[:2, :2]) @ circle
        a.plot(*ellipse, color="C0", lw=2 if k == 1 else 1.2, label="posterior, 1 and 2 sd" if k == 1 else None)
    a.plot(*weights[:, :2].T, "o", color="C3", ms=4, label="the sampled curves")
    a.set(xlabel="w₀ (intercept)", ylabel="w₁ (slope at 0)", xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    a.legend(loc="best")
a.set_title("posterior of the first two weights")

print(f"data points               {POINTS}")
print(f"weights M                 {DEGREE + 1}: "
      + ", ".join(f"{v:.2f} ± {s:.2f}" for v, s in zip(m, np.sqrt(np.diag(S)))))
print(f"log evidence              {evidence:.2f}")
if POINTS:
    print("log evidence by degree    " + "  ".join(f"{d}: {e:.1f}" for d, e in zip(degrees, by_degree)))
    print("wins in 200 new data sets " + "  ".join(f"{d}: {w:.0%}" for d, w in zip(degrees, wins)))
print(f"equivalent ridge λ = α/β  {alpha / beta:.4f}")
plt.show()
