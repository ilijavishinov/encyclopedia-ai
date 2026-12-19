"""Aleatoric vs epistemic uncertainty with an ensemble.

Trains several flexible regression models on bootstrap samples. The noise they expect is aleatoric
uncertainty (more data does not help); their disagreement is epistemic (it grows where data is missing).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 40             # training points (20 to 400)
NOISE = 0.3        # noise level; the true noise grows from left to right
MEMBERS = 8        # ensemble size
GAP_IN_DATA = True # no training points with 0.1 < x < 0.55
PROBE = 0.32       # x at which the numbers are printed
SEED = 12          # training data
ENSEMBLE_SEED = 1  # change it to retrain the ensemble on the same data
FEATURES = 40      # random cosine features per member
GAP = (0.1, 0.55)


def truth(x):
    return 0.8 * np.sin(2.5 * x) + 0.3 * x


def noise_sd(x):
    return NOISE * (0.3 + 0.35 * (x + 1))


def make_data(rng):
    x = rng.uniform(-1, 1, 10 * N)
    if GAP_IN_DATA:
        x = x[(x < GAP[0]) | (x > GAP[1])]
    x = x[:N]
    return x, truth(x) + noise_sd(x) * rng.normal(size=N)


def train_member(x, y, rng):
    """One ensemble member: returns functions for its mean mu(x) and its noise variance sigma²(x)."""
    pick = rng.integers(len(x), size=len(x))       # bootstrap: draw points with replacement
    x, y = x[pick], y[pick]
    frequency, phase = rng.normal(0, 2.5, FEATURES), rng.uniform(0, 2 * np.pi, FEATURES)

    def features(t):
        return np.c_[np.ones(len(t)), np.cos(np.outer(t, frequency) + phase)]

    # mean: ridge regression on random cosine features (a one-layer network with fixed hidden weights)
    F = features(x)
    ridge = np.diag([1e-6] + [0.5] * FEATURES)     # the intercept is almost free
    w = np.linalg.solve(F.T @ F + ridge, F.T @ y)

    # noise: straight-line fit to the log squared residuals. The log of a squared standard normal
    # averages -1.27, which is added back.
    log_r2 = np.log((y - F @ w) ** 2 + 1e-8) + 1.27
    slope, intercept = np.polyfit(x, log_r2, 1)
    return (lambda t: features(t) @ w), (lambda t: np.exp(intercept + slope * t))


# --- compute ------------------------------------------------------------
x, y = make_data(np.random.default_rng(SEED))
rng = np.random.default_rng(ENSEMBLE_SEED)
ensemble = [train_member(x, y, rng) for _ in range(MEMBERS)]


def predict(t):
    """Ensemble mean and the two parts of the predictive variance (law of total variance)."""
    means = np.array([mu(t) for mu, _ in ensemble])
    aleatoric = np.mean([variance(t) for _, variance in ensemble], axis=0)   # average expected noise
    epistemic = means.var(axis=0)                                            # disagreement about the mean
    return means, aleatoric, epistemic


grid = np.linspace(-1.6, 1.6, 321)
means, aleatoric, epistemic = predict(grid)
mean, total = means.mean(0), aleatoric + epistemic

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), height_ratios=[1.5, 1], sharex=True, layout="constrained")
for ax in (top, bottom):     # grey where there is no training data
    for low, high in [(-1.6, -1), (1, 1.6)] + ([GAP] if GAP_IN_DATA else []):
        ax.axvspan(low, high, color="0.94", lw=0)
    ax.axvline(PROBE, color="C7", lw=1.5)
top.fill_between(grid, mean - 2 * np.sqrt(total), mean + 2 * np.sqrt(total), color="C0", alpha=0.18, label="±2σ total")
top.fill_between(grid, mean - 2 * np.sqrt(aleatoric), mean + 2 * np.sqrt(aleatoric), color="C1", alpha=0.3, label="±2σ aleatoric")
for i, m in enumerate(means):
    top.plot(grid, m, color="C0", lw=0.9, alpha=0.7, label="ensemble members" if i == 0 else None)
top.plot(grid, mean, "k", lw=2.2, label="ensemble mean")
inside = abs(grid) <= 1
top.plot(grid[inside], truth(grid[inside]), "--", color="0.4", lw=1.5, label="true function")
top.plot(x, y, ".", color="0.35", ms=6, label=f"training data (n = {N})")
top.set(title="prediction (grey = no training data, red = probe)", ylabel="y", ylim=(-2.2, 2.2), xlim=(-1.6, 1.6))
top.legend(loc="upper center", ncols=3, frameon=True, edgecolor="none")

bottom.stackplot(grid, aleatoric, epistemic, colors=["C1", "C0"], alpha=0.75,
                 labels=["aleatoric: mean of the members' σ²", "epistemic: variance of the members' means"])
bottom.plot(grid[inside], noise_sd(grid[inside]) ** 2, "k--", lw=1.5, label="true noise variance")
bottom.set(title="predictive variance, stacked", xlabel="x", ylabel="variance",
           ylim=(0, 4.5 * aleatoric[inside].max()))
bottom.legend(loc="upper center", frameon=True, edgecolor="none")

print(f"{MEMBERS} members, {N} training points")
print(f"{'x':>6} {'aleatoric σ':>12} {'true noise σ':>13} {'epistemic σ':>12} {'epistemic share':>16}")
for point in dict.fromkeys([PROBE, -0.5, 1.4]):       # gap, inside the data, outside
    _, a, e = predict(np.array([point]))
    a, e = a[0], e[0]
    true_noise = f"{noise_sd(point):.3f}" if abs(point) <= 1 else "no data"
    print(f"{point:>6} {np.sqrt(a):>12.3f} {true_noise:>13} {np.sqrt(e):>12.3f} {e / (a + e):>16.0%}")
plt.show()
