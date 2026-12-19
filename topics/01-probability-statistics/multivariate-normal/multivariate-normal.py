"""Multivariate normal: sampling, conditioning and the Mahalanobis distance.

Samples three correlated normals through a Cholesky factor, conditions the first two on the third
with the Schur complement, and checks that squared Mahalanobis distances are chi-square.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
R12 = 0.0            # corr(X1, X2), -0.95 to 0.95
R13 = 0.7            # corr(X1, X3)
R23 = 0.7            # corr(X2, X3)
C = 1.0              # observed value: X3 = C (-2.5 to 2.5)
SHOW_SLICE = True    # highlight the samples with |X3 - C| < 0.15
SAMPLES = 3000
SEED = 21


def condition(mu, sigma, a, b, observed):
    """Mean and covariance of the variables a given that the variables b equal `observed`."""
    gain = sigma[np.ix_(a, b)] @ np.linalg.inv(sigma[np.ix_(b, b)])      # regression of a on b
    mean = mu[a] + gain @ (observed - mu[b])
    return mean, sigma[np.ix_(a, a)] - gain @ sigma[np.ix_(b, a)]         # the Schur complement


def ellipse(mean, sigma, radius=2):
    """Points at Mahalanobis distance `radius`: a circle pushed through the Cholesky factor."""
    angle = np.linspace(0, 2 * np.pi, 200)
    return mean[:, None] + radius * np.linalg.cholesky(sigma) @ np.array([np.cos(angle), np.sin(angle)])


# --- compute ------------------------------------------------------------
mu = np.zeros(3)
sigma = np.array([[1, R12, R13], [R12, 1, R23], [R13, R23, 1]])
det = np.linalg.det(sigma)
if np.linalg.eigvalsh(sigma)[0] < 1e-6:
    raise SystemExit(f"Not a covariance matrix (det = {det:.3f}): these three correlations cannot coexist.")

L = np.linalg.cholesky(sigma)                        # sigma = L L^T
z = np.random.default_rng(SEED).normal(size=(SAMPLES, 3))
x = mu + z @ L.T                                     # x = mu + L z for every row
mean_c, sigma_c = condition(mu, sigma, [0, 1], [2], np.array([C]))
sigma_c = sigma_c.round(12) + 0.0                     # tidy rounding errors such as -1e-17
partial = sigma_c[0, 1] / np.sqrt(sigma_c[0, 0] * sigma_c[1, 1])
near_c = abs(x[:, 2] - C) < 0.15

whitened = np.linalg.solve(L, (x - mu).T).T          # undo the stretching: independent N(0, 1) again
mahalanobis2 = (whitened**2).sum(1)
euclidean2 = ((x - mu) ** 2).sum(1)                  # ignores sigma
limit = chi2.ppf(0.99, 3)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained")
left.plot(x[:, 0], x[:, 1], ".", color="0.6", ms=3, alpha=0.5, label="samples (X₁, X₂)")
if SHOW_SLICE:
    left.plot(x[near_c, 0], x[near_c, 1], ".", color="C1", ms=6, label=f"samples with X₃ ≈ {C}")
left.plot(*ellipse(mu[:2], sigma[:2, :2]), "k--", label="2σ ellipse of (X₁, X₂)")
left.plot(*ellipse(mean_c, sigma_c), color="C0", lw=2.6, label=f"2σ ellipse given X₃ = {C}")
left.plot(*mean_c, "x", color="C0", ms=9, mew=2)
left.set(title=f"corr(X₁, X₂): {R12:.2f} overall, {partial:.2f} given X₃", xlabel="X₁", ylabel="X₂",
         xlim=(-3.6, 3.6), ylim=(-3.6, 4.9), aspect="equal")
left.legend(loc="upper left", ncols=2, frameon=True)

edges = np.linspace(0, 16, 41)
heights = [np.histogram(d2, edges)[0] / (SAMPLES * np.diff(edges)) for d2 in (mahalanobis2, euclidean2)]
grid = np.linspace(0.05, 16, 300)
right.stairs(heights[0], edges, fill=True, color="C0", alpha=0.4, label="Mahalanobis D²")
right.stairs(heights[1], edges, color="C3", lw=2, label="Euclidean ‖x‖² (ignores Σ)")
right.plot(grid, chi2.pdf(grid, 3), "k--", label="χ² density, 3 degrees of freedom")
right.axvline(limit, color="C7", ls=":", label=f"99% point = {limit:.2f}")
right.set(title="squared distance from the centre", xlabel="squared distance", ylabel="density", xlim=(0, 16),
          ylim=(0, min(0.6, 1.1 * max(0.26, np.max(heights)))))
right.legend(loc="upper right", frameon=True, framealpha=1)

print(f"det sigma                  {det:.3f}")
print(f"E[X1, X2 | X3 = {C}]       {mean_c.round(2)}")
print(f"Cov[X1, X2 | X3]           {sigma_c.round(2).tolist()}")
print(f"corr(X1, X2)               {R12:.2f} overall, {partial:.2f} given X3")
print(f"samples near X3 = {C}      {near_c.sum()}, with correlation {np.corrcoef(x[near_c, :2].T)[0, 1]:.2f}")
print(f"inside the 2-sigma ellipsoid  {np.mean(mahalanobis2 <= 4):.1%}   (theory {chi2.cdf(4, 3):.1%})")
print(f"flagged beyond 99% point   Mahalanobis {np.mean(mahalanobis2 > limit):.1%}, "
      f"Euclidean {np.mean(euclidean2 > limit):.1%}")
plt.show()
