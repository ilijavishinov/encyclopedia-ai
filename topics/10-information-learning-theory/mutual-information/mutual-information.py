"""Mutual information: dependence of any shape, in bits.

Samples a noisy relationship, computes its true mutual information, and
compares grid estimates (with their bias) to the nearest-neighbour estimator.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import digamma
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "circle"  # circle, line, parabola, sine, cross, independent
NOISE = 0.15      # standard deviation of the noise added to y
N = 500           # sample size
BINS = 8          # bins per axis in the top plot
SEED = 1

def uniform(u):
    return 1.5 * (2 * u - 1)

SHAPES = {        # name: (x from a uniform random number, curves y = f(x); one is picked at random)
    "circle": (lambda u: np.cos(np.pi * u), [lambda x: np.sqrt(1 - x**2), lambda x: -np.sqrt(1 - x**2)]),
    "line": (norm.ppf, [lambda x: x]),
    "parabola": (uniform, [lambda x: x**2 - 0.75]),
    "sine": (uniform, [lambda x: np.sin(2 * np.pi * x / 1.5)]),
    "cross": (uniform, [lambda x: x, lambda x: -x]),
    "independent": (uniform, [lambda x: 0 * x]),
}


def entropy_bits(density, step):
    p = density[density > 1e-300]
    return -(p * np.log2(p)).sum() * step


def true_information(make_x, curves):
    """I = h(Y) - h(Y|X), by integrating the exact densities on a fine grid."""
    x = make_x((np.arange(1000) + 0.5) / 1000)
    reach = max(abs(f(x)).max() for f in curves) + 6 * NOISE
    y, step = np.linspace(-reach, reach, 1200, retstep=True)
    y_given_x = np.mean([norm.pdf(y, f(x)[:, None], NOISE) for f in curves], axis=0)
    return entropy_bits(y_given_x.mean(0), step) - entropy_bits(y_given_x, step) / len(x)


def rank(v):
    return np.argsort(np.argsort(v))


def grid_information(x, y, bins):
    """Plug-in estimate on a grid with equally full rows and columns. Returns (plain, corrected, table)."""
    n = len(x)
    table = np.zeros((bins, bins))
    np.add.at(table, (rank(x) * bins // n, rank(y) * bins // n), 1)
    expected = table.sum(1, keepdims=True) * table.sum(0) / n   # counts if x and y were independent
    full = table > 0
    info = (table[full] / n * np.log2(table[full] / expected[full])).sum()
    bias = (full.sum() - 2 * bins + 1) / (2 * n * np.log(2))    # Miller-Madow: occupied cells only
    return info, info - bias, table / expected


def ksg_information(x, y, k=3):
    """Kraskov et al. (2004): how crowded is each axis within the distance to the k-th neighbour?"""
    dx, dy = abs(x[:, None] - x), abs(y[:, None] - y)
    both = np.maximum(dx, dy)
    np.fill_diagonal(both, np.inf)
    radius = np.sort(both, axis=1)[:, k - 1, None]
    nx, ny = (dx < radius).sum(1), (dy < radius).sum(1)         # these counts include the point itself
    return (digamma(k) + digamma(len(x)) - np.mean(digamma(nx) + digamma(ny))) / np.log(2)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
make_x, curves = SHAPES[SHAPE]
x = make_x(rng.random(N))
branch = rng.integers(0, len(curves), N)
y = np.choose(branch, [f(x) for f in curves]) + rng.normal(0, NOISE, N)
y_shuffled = rng.permutation(y)

truth, ksg = true_information(make_x, curves), ksg_information(x, y)
all_bins = np.arange(2, 41)
grid = np.array([grid_information(x, y, b)[:2] for b in all_bins])
shuffled = np.array([grid_information(x, y_shuffled, b)[0] for b in all_bins])
info, corrected, ratio = grid_information(x, y, BINS)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[1.4, 1], layout="constrained")
edges = [np.quantile(v, np.linspace(0, 1, BINS + 1)) for v in (x, y)]
image = top.pcolormesh(*edges, np.log2(np.maximum(ratio, 1 / 8)).T, cmap="RdBu_r", vmin=-3, vmax=3, alpha=0.6)
top.scatter(x, y, s=6, color="k", alpha=0.6)
top.grid(False)
top.set(title=f"{SHAPE}: correlation {np.corrcoef(x, y)[0, 1]:.2f}, true information {truth:.2f} bits",
        xlabel="x", ylabel="y")
fig.colorbar(image, ax=top, label="log₂ (observed / expected if independent)")

bottom.plot(all_bins, grid[:, 0], "C0", label="grid")
bottom.plot(all_bins, grid[:, 1], "C2", label="grid, bias-corrected")
bottom.plot(all_bins, shuffled, "C3", label="grid on shuffled pairs (should be 0)")
bottom.axhline(ksg, color="C6", label="nearest neighbours (KSG)")
bottom.axhline(truth, color="k", ls="--", label="true value")
bottom.axvline(BINS, color="0.6", ls=":")
bottom.set(xlabel="bins per axis", ylabel="estimated information (bits)")
bottom.legend()

print(f"relationship           {SHAPE}, noise {NOISE}, N = {N}")
print(f"Pearson correlation    {np.corrcoef(x, y)[0, 1]:.2f}")
print(f"true I(X;Y)            {truth:.3f} bits")
print(f"{f'grid, {BINS} bins':<23}{info:.3f}")
print(f"bias-corrected         {corrected:.3f}")
print(f"KSG                    {ksg:.3f}")
print(f"shuffled pairs         {shuffled[BINS - 2]:.3f}")
print(f"equivalent |rho|       {np.sqrt(1 - 2 ** (-2 * max(truth, 0))):.2f}")
plt.show()
