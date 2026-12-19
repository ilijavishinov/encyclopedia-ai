"""Bayesian optimization of an expensive function.

A Gaussian process guesses the whole function from a few evaluations. An acquisition function turns
the guess and its uncertainty into one number per x, and the next evaluation goes where it is largest.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
ACQUISITION = "ei"    # ei (expected improvement), ucb (upper confidence bound), pi (chance of improvement)
KAPPA = 2.0           # exploration weight of ucb, 0 to 5
XI = 0.2              # exploration bonus of ei and pi, 0 to 0.5 (on the page the same slider: ξ = κ / 10)
LENGTHSCALE = 0.08    # how quickly the model expects the function to change, 0.02 to 0.4
EVALUATIONS = 10      # evaluations after the three starting points

SIGNAL_VAR = 0.25     # prior variance of the function
JITTER = 1e-5         # tiny noise that keeps the matrix invertible


def f(x):
    """The hidden function: a narrow main peak, a broad lower bump and a ripple."""
    return (np.exp(-(x - 0.72) ** 2 / 0.006) + 0.55 * np.exp(-(x - 0.25) ** 2 / 0.02)
            + 0.18 * np.sin(14 * x) - 0.1)


def kernel(a, b):
    return SIGNAL_VAR * np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * LENGTHSCALE**2))


def posterior(x, y, grid):
    """Mean and standard deviation of the Gaussian process at every grid point."""
    L = np.linalg.cholesky(kernel(x, x) + JITTER * np.eye(len(x)))
    alpha = solve_triangular(L.T, solve_triangular(L, y - y.mean(), lower=True))
    k = kernel(grid, x)
    v = solve_triangular(L, k.T, lower=True)
    return y.mean() + k @ alpha, np.sqrt(np.maximum(SIGNAL_VAR - (v**2).sum(axis=0), 1e-12))


def acquisition(mean, sd, best):
    if ACQUISITION == "ucb":
        return mean + KAPPA * sd                # optimism: a plausible high value
    z = (mean - best - XI) / sd
    if ACQUISITION == "pi":
        return norm.cdf(z)                      # chance to beat the best value by more than XI
    return (mean - best - XI) * norm.cdf(z) + sd * norm.pdf(z)   # average amount by which it is beaten


# --- compute ------------------------------------------------------------
grid = np.linspace(0, 1, 300)
truth = f(grid)
x = np.array([0.08, 0.5, 0.95])
y = f(x)
steps = []
for _ in range(EVALUATIONS + 1):
    mean, sd = posterior(x, y, grid)
    score = acquisition(mean, sd, y.max())
    pick = grid[score.argmax()]
    steps.append((x, y, mean, sd, score, pick))
    x, y = np.r_[x, pick], np.r_[y, f(pick)]

# --- draw ---------------------------------------------------------------
shown = sorted({0, min(3, EVALUATIONS), EVALUATIONS})
fig, axes = plt.subplots(2, len(shown), figsize=(11, 5.6), height_ratios=[2, 1], sharex=True,
                         squeeze=False, layout="constrained")
for (top, bottom), step in zip(axes.T, shown):
    x, y, mean, sd, score, pick = steps[step]
    top.fill_between(grid, mean - 2 * sd, mean + 2 * sd, color="C0", alpha=0.18, lw=0)
    top.plot(grid, truth, color="C2", ls="--", label="hidden function")
    top.plot(grid, mean, color="C0", lw=2.2, label="GP mean ± 2 sd")
    top.plot(x, y, "o", color="C1", mec="white", ms=8, label="evaluations")
    if step:
        top.plot(x[-1], y[-1], "o", color="C1", mec="k", mew=1.8, ms=9, label="latest")
    bottom.fill_between(grid, score, min(score.min(), 0), color="C3", alpha=0.3, lw=0)
    bottom.plot(grid, score, color="C3")
    for ax in (top, bottom):
        ax.axvline(pick, color="C3", ls=":", lw=1.6, label="next proposal" if ax is top else None)
    top.set(title=f"{len(x)} evaluations, best {y.max():.3f}", ylim=(-1.1, 1.9))
    bottom.set(xlabel="x", xlim=(0, 1))
axes[0, -1].legend(loc="lower right", ncols=2, fontsize=7.5)
axes[1, 0].set_ylabel(f"acquisition ({ACQUISITION})")

print(f"true maximum {truth.max():.4f} at x = {grid[truth.argmax()]:.3f}")
print("evaluation       x    f(x)    best   simple regret")
for i in range(len(x)):
    if i >= 2:
        best = y[:i + 1].max()
        print(f"{i + 1:>10}   {x[i]:.3f}  {y[i]:6.3f}  {best:6.3f}   {truth.max() - best:.4f}")
plt.show()
