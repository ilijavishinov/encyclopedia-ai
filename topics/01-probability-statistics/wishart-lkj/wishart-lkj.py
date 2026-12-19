"""Wishart, inverse-Wishart & LKJ: priors for covariance matrices.

Draws covariance matrices from three priors and looks at one pair of variables: its ellipse, its
correlation, and whether large variances come together with strong correlations.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

# --- knobs (same as on the page) ---------------------------------------
PRIOR = "inverse-wishart"  # inverse-wishart, wishart, lkj
D = 4                      # number of variables (2 to 10)
DF_EXTRA = 2.0             # nu - d + 1 for the Wishart and inverse-Wishart (0.5 to 30)
ETA = 1.0                  # LKJ shape: 1 = uniform over correlation matrices (0.2 to 20)
SAMPLES = 2000
SEED = 1

nu = D - 1 + DF_EXTRA      # degrees of freedom


def bartlett(rng):
    """Triangular A with A A^T ~ Wishart(I, nu): chi-distributed diagonal, N(0, 1) below it."""
    A = np.tril(rng.normal(size=(SAMPLES, D, D)), -1)
    i = np.arange(D)
    A[:, i, i] = np.sqrt(rng.chisquare(nu - i, (SAMPLES, D)))
    return A


def lkj(rng):
    """Correlation matrices with density det(R)^(eta - 1), by the C-vine method (2009)."""
    partial, R = np.zeros((SAMPLES, D, D)), np.tile(np.eye(D), (SAMPLES, 1, 1))
    b = ETA + (D - 1) / 2
    for k in range(D - 1):
        b -= 0.5
        for i in range(k + 1, D):
            r = partial[:, k, i] = 2 * rng.beta(b, b, SAMPLES) - 1   # correlation of k and i given 0 .. k-1
            for j in reversed(range(k)):                             # then drop the conditioning, one by one
                pi, pk = partial[:, j, i], partial[:, j, k]
                r = r * np.sqrt((1 - pi**2) * (1 - pk**2)) + pi * pk
            R[:, k, i] = R[:, i, k] = r
    return R


def ranks(v):
    return np.argsort(np.argsort(v))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
if PRIOR == "lkj":
    sds = abs(rng.normal(size=(SAMPLES, D)))                 # separate half-normal scales
    cov = sds[:, :, None] * lkj(rng) * sds[:, None, :]       # diag(sd) R diag(sd)
    a = ETA - 1 + D / 2
elif PRIOR == "wishart":
    A = bartlett(rng)
    cov = A @ A.transpose(0, 2, 1) / nu                      # divided by nu: the mean is the identity
    a = (nu - 1) / 2
else:
    A_inv = np.linalg.inv(bartlett(rng))
    cov = A_inv.transpose(0, 2, 1) @ A_inv                   # (A A^T)^-1
    a = (nu - D + 1) / 2
s1, s2 = np.sqrt(cov[:, -2, -2]), np.sqrt(cov[:, -1, -1])    # keep one pair of variables
r = cov[:, -2, -1] / (s1 * s2)
s1, s2 = s1 / np.median(s1), s2 / np.median(s1)              # scales relative to the median
tie = np.corrcoef(ranks(s1), ranks(abs(r)))[0, 1]

# --- draw ---------------------------------------------------------------
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained")
angle = np.linspace(0, 2 * np.pi, 200)
for n in range(18):                                          # 1-sigma ellipses of the sampled matrices
    left.plot(s1[n] * np.cos(angle), s2[n] * (r[n] * np.cos(angle) + np.sqrt(1 - r[n] ** 2) * np.sin(angle)),
              color="C0", lw=1.2, alpha=0.75, label="18 sampled covariances" if n == 0 else None)
left.plot(np.cos(angle), np.sin(angle), "k--", lw=1.2, label="median sd, no correlation")
left.set(title=f"{PRIOR}, d = {D}", xlabel="variable i", ylabel="variable j", xlim=(-3, 3), ylim=(-3, 3.8),
         aspect="equal")
left.legend(loc="upper left", frameon=True, framealpha=0.9)

grid = np.linspace(-0.998, 0.998, 300)
theory = beta.pdf((grid + 1) / 2, a, a) / 2                  # (r + 1) / 2 follows a symmetric Beta
heights, _, _ = middle.hist(r, 40, (-1, 1), density=True, color="C0", alpha=0.45, label="samples")
middle.plot(grid, theory, color="C1", lw=2.2, label=f"theory: Beta({a:.4g}, {a:.4g})")
middle.set(title="correlation of one pair", xlabel="r", ylabel="density", xlim=(-1, 1),
           xticks=[-1, -0.5, 0, 0.5, 1], ylim=(0, 1.3 * max(0.6, heights.max())))
middle.legend(loc="upper right")

right.plot(np.log10(s1[:900]), r[:900], ".", color="C6", ms=4, alpha=0.45)
right.set(title=f"rank corr(σ₁, |r|) = {tie:.2f}", xlabel="log₁₀ σ₁ (relative to the median)",
          ylabel="r", xlim=(-1.5, 1.5), ylim=(-1, 1))

print(f"prior                    {PRIOR}, d = {D}, " + (f"eta = {ETA}" if PRIOR == "lkj" else f"nu = {nu:g}"))
print(f"Beta parameter a         {a:.2f}")
print(f"sd of r                  {r.std():.3f}   (theory {np.sqrt(1 / (2 * a + 1)):.3f})")
print(f"P(|r| > 0.5)             {np.mean(abs(r) > 0.5):.1%}   (theory {2 * beta.cdf(0.25, a, a):.1%})")
print(f"rank corr(sd, |r|)       {tie:.2f}")
print(f"sd: 99th percentile / median  {np.quantile(s1, 0.99):.2f}")
plt.show()
