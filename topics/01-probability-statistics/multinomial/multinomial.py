"""Multinomial distribution: counts of a loaded three-sided die.

Rolls the die n times in many experiments and shows the observed shares inside the probability
triangle, next to the exact probabilities, the covariance ellipse and Pearson's X² statistic.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
PROBABILITIES = "fair"  # fair, skewed, rare, or your own list such as [0.5, 0.3, 0.2]
N = 30                  # rolls per experiment
SHOW_PMF = True         # the exact probability of every possible result
EXPERIMENTS = 4000
SEED = 5

PRESETS = {"fair": [1 / 3, 1 / 3, 1 / 3], "skewed": [0.6, 0.3, 0.1], "rare": [0.9, 0.08, 0.02]}
CORNERS = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])   # one corner of the triangle per category
CHI2_95 = 5.991         # 95% point of the chi-square distribution with 2 degrees of freedom


def roll(rng, p, n, experiments):
    """Categorical draws: the first face whose cumulative probability exceeds u. Then count the faces."""
    u = rng.random((experiments, n))
    faces = np.searchsorted(np.cumsum(p)[:-1], u, side="right")
    return np.stack([(faces == i).sum(axis=1) for i in range(len(p))], axis=1)


def multinomial_pmf(counts, p):
    """n! / (n1! n2! n3!) times p1^n1 p2^n2 p3^n3, with logs."""
    orderings = gammaln(counts.sum(axis=1) + 1) - gammaln(counts + 1).sum(axis=1)
    return np.exp(orderings + counts @ np.log(p))


def pearson_x2(counts, p):
    expected = counts.sum(axis=-1, keepdims=True) * p
    return ((counts - expected)**2 / expected).sum(axis=-1)


# --- compute ------------------------------------------------------------
p = np.array(PRESETS[PROBABILITIES] if isinstance(PROBABILITIES, str) else PROBABILITIES)
counts = roll(np.random.default_rng(SEED), p, N, EXPERIMENTS)

# every possible result (a, b, c) with a + b + c = N, and how likely it is
a, b = np.array([(i, j) for i in range(N + 1) for j in range(N + 1 - i)]).T
lattice = np.c_[a, b, N - a - b]
pmf = multinomial_pmf(lattice, p)

covariance = N * (np.diag(p) - np.outer(p, p))   # Var = n p (1-p), Cov = -n p_i p_j
sd = np.sqrt(np.diag(covariance))
correlation = covariance[0, 1] / (sd[0] * sd[1])
x2_exact = pmf[pearson_x2(lattice, p) > CHI2_95].sum()
missing_exact = ((1 - p)**N).sum() - (p**N).sum()  # inclusion-exclusion for three categories

# --- draw ---------------------------------------------------------------
fig, (tri, bars) = plt.subplots(1, 2, figsize=(10, 5.2), width_ratios=[1.7, 1], layout="constrained")
tri.plot(*CORNERS[[0, 1, 2, 0]].T, color="0.5", lw=1.2)
if SHOW_PMF:
    shown = pmf > 0.004 * pmf.max()
    shade = 0.08 + 0.6 * np.sqrt(pmf[shown] / pmf.max())
    tri.scatter(*(lattice[shown] / N @ CORNERS).T, c=shade, vmin=0, vmax=1, s=min(150, (270 / N)**2),
                label="exact PMF (darker = likelier)")
jitter = np.random.default_rng(9).uniform(-0.25, 0.25, (150, 2)) / N   # so that equal results do not overlap
tri.scatter(*(counts[-150:] / N @ CORNERS + jitter[:len(counts)]).T, s=10, color="C4",
            label="shares in the last 150 experiments")

# the ellipse: a circle of radius 2 pushed through a square root of the covariance matrix
angle = np.linspace(0, 2 * np.pi, 200)
values, vectors = np.linalg.eigh(CORNERS.T @ covariance @ CORNERS / N**2)
ellipse = 2 * np.c_[np.cos(angle), np.sin(angle)] * np.sqrt(values) @ vectors.T + p @ CORNERS
tri.plot(*ellipse.T, "k--", lw=1.3, label="2σ covariance ellipse")
tri.plot(*(p @ CORNERS), "ko", ms=8, mec="white", label="true p")
for i, (corner, align, dy) in enumerate(zip(CORNERS, ["left", "right", "center"], [-0.13, -0.13, 0.04])):
    tri.text(corner[0], corner[1] + dy, f"category {i + 1}: p = {p[i]:.2f}", color=f"C{i}", ha=align)
tri.set(aspect="equal", xlim=(-0.14, 1.14), ylim=(-0.15, 0.98))
tri.set_axis_off()
tri.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2)

faces = np.arange(1, 4)
bars.bar(faces, counts[-1], 0.55, color=["C0", "C1", "C2"], alpha=0.85)
lower = np.minimum(2 * sd, N * p)       # a count cannot go below zero
bars.errorbar(faces, N * p, [lower, 2 * sd], fmt="k_", ms=26, mew=2, label="expected n·p ± 2 sd")
top = 1.2 * max(counts[-1].max(), (N * p + 2 * sd).max())
bars.set(title="counts in the last experiment", xlabel="category", ylabel="count", xticks=faces, ylim=(0, top))
bars.legend(loc="upper right")

x2 = pearson_x2(counts, p)
print(f"p = {np.round(p, 3)}, n = {N}, {EXPERIMENTS} experiments\n")
print(f"{'':<31}{'exact':>8}{'simulated':>11}")
print(f"{'corr(N1, N2)':<31}{correlation:8.3f}{np.corrcoef(counts[:, 0], counts[:, 1])[0, 1]:11.3f}")
print(f"{'share with X² > 5.99':<31}{x2_exact:8.1%}{(x2 > CHI2_95).mean():11.1%}   (chi-square says 5%)")
print(f"{'some category never shows up':<31}{missing_exact:8.1%}{(counts == 0).any(axis=1).mean():11.1%}")
print(f"\nlast experiment: counts {counts[-1]}, X² = {x2[-1]:.2f}")
plt.show()
