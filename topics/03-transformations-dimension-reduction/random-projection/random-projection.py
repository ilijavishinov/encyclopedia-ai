"""Random projections & the Johnson-Lindenstrauss lemma.

Multiplies high-dimensional points by a completely random matrix and checks how
well all pairwise distances survive. Nothing is learned from the data.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
N_POINTS = 60
DIM = 500          # original dimension D
K = 30             # projected dimension k
MATRIX = "gauss"   # gauss: N(0, 1) entries, sign: random +1 / -1 (Achlioptas)
SEED = 0
SWEEP = [2, 5, 10, 20, 40, 80, 160, 300]  # values of k in the second plot


def random_matrix(k, d, rng):
    if MATRIX == "gauss":
        return rng.normal(size=(k, d))
    return rng.choice([-1.0, 1.0], size=(k, d))


def project(X, k, rng):
    """y = R x / sqrt(k). The factor keeps squared lengths unchanged on average."""
    return X @ random_matrix(k, X.shape[1], rng).T / np.sqrt(k)


def squared_distances(X):
    """|a - b|^2 = |a|^2 + |b|^2 - 2 a.b for every pair of rows, each pair once."""
    sq = (X**2).sum(1)
    all_pairs = sq[:, None] + sq[None, :] - 2 * X @ X.T
    return all_pairs[np.triu_indices(len(X), 1)]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = rng.normal(size=(N_POINTS, DIM))
before = squared_distances(X)
ratios = squared_distances(project(X, K, rng)) / before
worst = [abs(squared_distances(project(X, k, rng)) / before - 1).max() for k in SWEEP]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[1.3, 1], layout="constrained")
right = max(2, ratios.max() * 1.05)
r = np.linspace(0.01, right, 400)
density = K * chi2.pdf(r * K, K)       # the ratio is a chi-square with k degrees of freedom, divided by k
bars = top.hist(ratios, bins=50, range=(0, right), density=True, label=f"all {len(ratios)} pairs")[0]
top.plot(r, density, lw=2.2, label="theory: $\\chi^2_k/k$")
top.axvline(1, color="k", ls="--", lw=1.2)
top.set(title=f"{DIM} dimensions projected to {K}", xlabel="squared distance after / before",
        ylabel="density",
        xlim=(0, right), ylim=(0, 1.15 * max(density.max(), bars.max())))
top.legend(loc="upper right")

k = np.linspace(3, 300, 300)
bottom.plot(SWEEP, worst, "o-", color="C2", label="measured, worst of all pairs")
bottom.plot(k, np.sqrt(8 * np.log(N_POINTS) / k), color="0.5", ls="--",
            label="JL rule $\\sqrt{8\\,\\ln n\\,/\\,k}$ (for $\\varepsilon<1$)")
bottom.axvline(K, color="C0", lw=1.2, label=f"your k = {K}")
bottom.set(title="largest relative error of a squared distance", xlabel="projected dimension k",
           ylabel="$\\varepsilon$", xlim=(0, 305), ylim=(0, 1.05 * max(1.2, *worst)))
bottom.legend(loc="upper right")

print(f"compression         {DIM} -> {K}")
print(f"ratios              min {ratios.min():.3f}, max {ratios.max():.3f}")
print(f"sd of ratios        {ratios.std(ddof=1):.3f}   theory sqrt(2/k) = {np.sqrt(2 / K):.3f}")
print(f"k for +-20% error   {8 * np.log(N_POINTS) / 0.2**2:.0f} by the rule k = 8 ln(n) / eps^2")
plt.show()
