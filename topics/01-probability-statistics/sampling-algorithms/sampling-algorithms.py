"""Sampling algorithms: turning uniform random numbers into any distribution.

Runs the inverse-CDF method, rejection sampling, Box-Muller and the alias method,
each using only uniform random numbers, and checks every output against its target.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, norm

# --- knobs (same as on the page) ---------------------------------------
N = 20_000       # samples per method (pairs for Box-Muller)
ENVELOPE = 1.0   # rejection: height M of the envelope, in units of the target's maximum (0.6 to 3)
K = 6            # alias method: number of outcomes (3 to 8)
SEED = 9
WEIGHTS = np.array([5, 1, 3, 0.5, 2, 4, 1.5, 0.8])   # the first K, divided by their sum

rng = np.random.default_rng(SEED)


def target(x):
    """Two-humped density on [0, 1]."""
    return 0.55 * beta.pdf(x, 2, 9) + 0.45 * beta.pdf(x, 9, 3)


grid = np.linspace(0, 1, 2001)
height = target(grid)
cdf = np.r_[0, np.cumsum((height[1:] + height[:-1]) / 2)]   # numerical integral of the density
cdf /= cdf[-1]


def inverse_cdf(n):
    """Read u across to the CDF and down to x, by swapping the two axes of the CDF table."""
    u = rng.random(n)
    return u, np.interp(u, cdf, grid)


def rejection(n, M):
    """Throw darts uniformly under a flat envelope of height M until n of them land under the target."""
    darts = np.empty((2, 0))
    while True:
        darts = np.hstack([darts, rng.random((2, n))])
        x, y = darts[0], darts[1] * M
        accepted = y <= target(x)
        if accepted.sum() >= n:
            thrown = np.flatnonzero(accepted)[n - 1] + 1
            return x[:thrown], y[:thrown], accepted[:thrown]


def box_muller(n):
    """Two uniforms -> random angle and random radius -> two independent normals."""
    u1, u2 = 1 - rng.random(n), rng.random(n)   # 1 - u avoids log(0)
    r, angle = np.sqrt(-2 * np.log(u1)), 2 * np.pi * u2
    return r * np.cos(angle), r * np.sin(angle)


def build_alias_table(p):
    """Vose's method: top up every column below 1 with a piece of a column above 1."""
    keep, alias = np.ones(len(p)), np.arange(len(p))
    level = p * len(p)
    small = [i for i, v in enumerate(level) if v < 1]
    large = [i for i, v in enumerate(level) if v >= 1]
    while small and large:
        a, b = small.pop(), large.pop()
        keep[a], alias[a] = level[a], b
        level[b] -= 1 - level[a]
        (small if level[b] < 1 else large).append(b)
    return keep, alias


def alias_sample(n, keep, alias):
    """Pick a column, then flip its coin: keep the column's own outcome or take its alias."""
    column = rng.integers(0, len(keep), n)
    return np.where(rng.random(n) < keep[column], column, alias[column])


def ks_distance(samples, cdf_function):
    """Largest gap between the samples' staircase CDF and the target CDF."""
    F, n = cdf_function(np.sort(samples)), len(samples)
    return max((np.arange(1, n + 1) / n - F).max(), (F - np.arange(n) / n).max())


# --- compute ------------------------------------------------------------
target_cdf = lambda x: np.interp(x, grid, cdf)
M = ENVELOPE * height.max()
u, x_inverse = inverse_cdf(N)
dart_x, dart_y, accepted = rejection(N, M)
x_rejection = dart_x[accepted]
z1, z2 = box_muller(N)
normals = np.r_[z1, z2]
p = WEIGHTS[:K] / WEIGHTS[:K].sum()
keep, alias = build_alias_table(p)
frequency = np.bincount(alias_sample(N, keep, alias), minlength=K) / N

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 2, figsize=(9, 12), layout="constrained")
ax[0, 0].plot(grid, cdf, lw=2.2, label="CDF of the target")
ax[0, 0].hlines(u[:14], 0, x_inverse[:14], color="C1", lw=1, label="uniform u, read across ...")
ax[0, 0].vlines(x_inverse[:14], 0, u[:14], color="C2", lw=1, label="... and down to the sample x")
ax[0, 0].set(title="inverse CDF: 14 of the samples", xlabel="x", ylabel="u = F(x)", ylim=(0, 1.5))

for hit, color, label in [(True, "C2", "accepted darts"), (False, "C7", "rejected darts")]:
    show = np.flatnonzero(accepted[:500] == hit)
    ax[1, 0].plot(dart_x[show], dart_y[show], ".", ms=4, color=color, label=label)
ax[1, 0].plot(grid, height, lw=2.2, label="target density")
ax[1, 0].axhline(M, color="k", ls="--", label="envelope M")
ax[1, 0].fill_between(grid, np.minimum(height, M), height, color="C7", alpha=0.3)   # lost if M is low
ax[1, 0].set(title="rejection: the first 500 darts", xlabel="x", ylim=(0, 1.45 * max(M, height.max())))

i = np.argmax(np.hypot(z1, z2) > 1.5)   # highlight one pair that is easy to see
ax[2, 0].plot(z1[:600], z2[:600], ".", ms=4, alpha=0.5, label="pairs (Z₁, Z₂)")
ax[2, 0].add_patch(plt.Circle((0, 0), np.hypot(z1[i], z2[i]), fill=False, ls="--"))
ax[2, 0].plot([0, z1[i]], [0, z2[i]], "o-", color="C1", lw=2, label="one pair: its radius and angle")
ax[2, 0].set(title="Box–Muller: 600 of the pairs", xlabel="Z₁", ylabel="Z₂", ylim=(-3.7, 5.5))
ax[2, 0].set_aspect("equal", adjustable="datalim")

outcomes, colors = np.arange(1, K + 1), [f"C{i}" for i in range(K)]
ax[3, 0].bar(outcomes, keep, color=colors, alpha=0.8)
ax[3, 0].bar(outcomes, 1 - keep, bottom=keep, color=[colors[a] for a in alias], alpha=0.8)
for i in np.flatnonzero(keep < 0.999):
    ax[3, 0].text(i + 1, (1 + keep[i]) / 2, alias[i] + 1, ha="center", va="center", weight="bold")
ax[3, 0].set(title="alias table: own outcome below, alias on top", xlabel="column", ylabel="coin")
ax[3, 1].bar(outcomes, frequency, 0.7, color=colors, alpha=0.55)
ax[3, 1].plot(outcomes, p, "ko", ms=5, label="target probabilities")
ax[3, 1].set(title="result: observed frequencies", xlabel="outcome", ylabel="probability")

print(f"{'method':<14}{'uniforms per sample':>20}{'KS distance':>13}{'5% critical':>13}")
for row, name, samples, per_sample, cdf_function, density in [
        (0, "inverse CDF", x_inverse, 1, target_cdf, target),
        (1, "rejection", x_rejection, 2 * len(accepted) / N, target_cdf, target),
        (2, "Box-Muller", normals, 1, norm.cdf, norm.pdf)]:
    x = np.linspace(samples.min(), samples.max(), 400)
    ax[row, 1].hist(samples, 48, density=True, color="C2", alpha=0.45, label=f"{len(samples)} samples")
    ax[row, 1].plot(x, density(x), lw=2, color="C0", label="target density")
    ax[row, 1].set(title=f"result: {name}", xlabel="x", ylabel="density")
    distance, critical = ks_distance(samples, cdf_function), 1.36 / np.sqrt(len(samples))
    print(f"{name:<14}{per_sample:>20.2f}{distance:>13.4f}{critical:>13.4f}")
for a in [*ax[:3, 0], *ax[:, 1]]:
    a.legend(ncols=2 if a is ax[1, 0] else 1)

print(f"{'alias':<14}{2:>20.2f}   total-variation distance {abs(frequency - p).sum() / 2:.4f}")
covered = np.minimum(height, M).sum() / height.sum()   # share of the target that lies under the envelope
print(f"\nrejection: M = {M:.2f}, accepted {accepted.mean():.1%}, theory {covered / M:.1%}")
print(f"Box-Muller: corr(Z1, Z2) = {np.corrcoef(z1, z2)[0, 1]:.3f}, variance = {normals.var():.3f}")
plt.show()
