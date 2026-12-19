"""Box-Cox power transforms.

Reshapes skewed positive data with one parameter λ and finds the λ that makes
the result look most normal, by maximum likelihood.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
SOURCE = "lognormal"  # lognormal, exponential, gamma, square, reciprocal
LAMBDA = 1.0          # the transform to look at (1 = no change), or None for the best one
N = 400
STANDARDIZE = False   # z-score after transforming: changes the axis, never the shape
SEED = 0

rng = np.random.default_rng(SEED)
SOURCES = {           # all values must be positive
    "lognormal": lambda: np.exp(rng.normal(1, 0.7, N)),
    "exponential": lambda: rng.exponential(2, N) + 0.05,
    "gamma": lambda: rng.gamma(1.5, 2, N) + 0.05,
    "square": lambda: np.maximum(0.01, rng.normal(4, 1.2, N))**2,
    "reciprocal": lambda: 1 / np.maximum(0.05, rng.normal(1, 0.18, N)),
}


def box_cox(x, lam):
    return np.log(x) if abs(lam) < 1e-6 else (x**lam - 1) / lam


def log_likelihood(x, lam):
    """Profile log-likelihood: small variance is good, but shrinking the data must not count as a win."""
    return -len(x) / 2 * np.log(box_cox(x, lam).var()) + (lam - 1) * np.log(x).sum()


def z_score(y):
    return (y - y.mean()) / y.std()


def skewness(y):
    return np.mean(z_score(y)**3)


# --- compute ------------------------------------------------------------
x = SOURCES[SOURCE]()
grid = np.linspace(-2, 2, 401)
profile = np.array([log_likelihood(x, lam) for lam in grid])
best = grid[profile.argmax()]
lam = best if LAMBDA is None else LAMBDA
y = box_cox(x, lam)
if STANDARDIZE:
    y = z_score(y)
quantiles = norm.ppf((np.arange(N) + 0.5) / N)      # what a sorted normal sample should look like


def qq_correlation(y):
    return np.corrcoef(quantiles, np.sort(y))[0, 1]


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["x", "y"], ["qq", "profile"]], figsize=(9.5, 7), layout="constrained")
for key, data, color, title in [("x", x, "C1", f"original x ({SOURCE}), skewness {skewness(x):.2f}"),
                                ("y", y, "C0", f"transformed, λ = {lam:.2f}, skewness {skewness(y):.2f}")]:
    low, high = np.quantile(data, [0.002, 0.998])   # leave out the most extreme values
    margin = 0.05 * (high - low)
    edges = np.linspace(low - margin, high + margin, 31)
    counts = np.histogram(data, edges)[0]
    ax[key].bar(edges[:-1], counts / N / (edges[1] - edges[0]), edges[1] - edges[0], align="edge",
                color=color, edgecolor="white", lw=0.5)
    t = np.linspace(edges[0], edges[-1], 200)
    ax[key].plot(t, norm.pdf(t, data.mean(), data.std()), "k--", lw=1.5, label="normal, same mean and sd")
    ax[key].set(title=title, ylabel="density")
    ax[key].legend(loc="upper right")
ax["y"].set_ylim(top=1.15 * ax["y"].get_ylim()[1])  # room for the legend

ax["qq"].axline((0, 0), slope=1, color="0.5", ls="--", label="perfectly normal")
ax["qq"].plot(quantiles, np.sort(z_score(y)), ".", color="C0", label="sorted data")
ax["qq"].set(title=f"normal Q–Q plot, correlation {qq_correlation(y):.4f}", xlabel="normal quantile",
             ylabel="standardized transformed value")
ax["qq"].legend(loc="upper left")

ax["profile"].plot(grid, profile, color="C1", lw=2.5)
ax["profile"].axvline(best, color="0.5", ls="--", label=f"best λ = {best:.2f}")
ax["profile"].plot(lam, log_likelihood(x, lam), "o", color="C0", ms=8, label=f"shown: λ = {lam:.2f}")
ax["profile"].set(title="profile log-likelihood", xlabel="λ", ylabel="ℓ(λ)",
                  ylim=(np.quantile(profile, 0.1), profile.max() + 0.08 * np.ptp(profile)))
ax["profile"].legend(loc="lower center", frameon=True, framealpha=1, edgecolor="none")

print(f"source           {SOURCE}, n = {N}")
print(f"best lambda      {best:.2f}")
print(f"{'':<17}{'skewness':>9}{'Q-Q correlation':>18}")
for name, values in [("original", x), (f"lambda = {lam:.2f}", y), (f"lambda = {best:.2f}", box_cox(x, best))]:
    print(f"{name:<17}{skewness(values):>9.2f}{qq_correlation(values):>18.4f}")
plt.show()
