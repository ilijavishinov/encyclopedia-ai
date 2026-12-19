"""Double/debiased machine learning.

Estimates one number, the effect theta of T on Y, while flexible models handle
the confounder x. Compares a plug-in estimate with residual-on-residual
regression, without and with cross-fitting.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
THETA = 0.5       # true effect
K_OUTCOME = 80    # neighbours averaged by the outcome model (small: wiggly, large: too smooth)
K_TREATMENT = 40  # the same for the treatment model
CONFOUNDING = 1.0
N = 500
FOLDS = 5
REPEATS = 400
SEED = 2


def simulate(rng):
    x = np.sort(rng.uniform(-2, 2, N))
    wave = np.sin(2.5 * x)
    t = CONFOUNDING * wave + rng.normal(0, 0.8, N)
    y = THETA * t + 2 * wave + 0.5 * x + rng.normal(size=N)
    return x, t, y


def knn(x, v, at, k):
    """Average of v over the k nearest neighbours of each point in `at` (x is sorted)."""
    k = min(k, len(x))
    start = np.clip(np.searchsorted(x, at) - k, 0, len(x) - k)
    for _ in range(k):                       # slide each window right while that brings it closer
        right = np.minimum(start + k, len(x) - 1)
        start += (start + k < len(x)) & (x[right] - at < at - x[start])
    total = np.r_[0, np.cumsum(v)]
    return (total[start + k] - total[start]) / k


def cross_fit(x, v, k):
    """Predict every point with a model that never saw it: every FOLDS-th row is held out in turn."""
    prediction = np.empty(N)
    for fold in range(FOLDS):
        held_out = np.arange(N) % FOLDS == fold
        prediction[held_out] = knn(x[~held_out], v[~held_out], x[held_out], k)
    return prediction


def residual_regression(y_left, t_left):
    theta = t_left @ y_left / (t_left @ t_left)
    noise = y_left - theta * t_left
    se = np.sqrt(np.sum((t_left * noise) ** 2)) / (t_left @ t_left)
    return theta, se


def estimate(x, t, y):
    # plug-in: only the outcome model g(x) is learned; solves theta = sum T(Y - g) / sum T²
    plug_in = t @ (y - cross_fit(x, y, K_OUTCOME)) / (t @ (t - cross_fit(x, t, K_OUTCOME)))
    # orthogonal: take x out of both Y and T, then regress leftovers on leftovers
    same = residual_regression(y - knn(x, y, x, K_OUTCOME), t - knn(x, t, x, K_TREATMENT))
    leftovers = y - cross_fit(x, y, K_OUTCOME), t - cross_fit(x, t, K_TREATMENT)
    return plug_in, same[0], *residual_regression(*leftovers), leftovers


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x, t, y = simulate(rng)
_, _, theta_hat, se, (y_left, t_left) = estimate(x, t, y)
runs = np.array([estimate(*simulate(rng))[:4] for _ in range(REPEATS)])
coverage = np.mean(abs(runs[:, 2] - THETA) < 1.96 * runs[:, 3])
dt, dy = t - t.mean(), y - y.mean()
names = ["plug-in (outcome model only)", "orthogonal, same data", "orthogonal + cross-fitting"]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["y", "left"], ["t", "left"], ["hist", "hist"]], figsize=(10, 8),
                             height_ratios=[1, 1, 1.5], layout="constrained")
for key, v, k, color, name in [("y", y, K_OUTCOME, "C0", "outcome"), ("t", t, K_TREATMENT, "C1", "treatment")]:
    ax[key].scatter(x, v, s=8, alpha=0.4, color=color, lw=0)
    ax[key].plot(x, knn(x, v, x, k), color="k", lw=2)
    ax[key].set(title=f"{name} model ({k} neighbours)", ylabel=name)
ax["t"].set(xlabel="confounder x")
ax["left"].scatter(t_left, y_left, s=10, alpha=0.5, color="C2", lw=0)
edge = np.array([t_left.min(), t_left.max()])
ax["left"].plot(edge, theta_hat * edge, color="C2", lw=2.5, label=f"slope = estimate {theta_hat:.2f}")
ax["left"].plot(edge, THETA * edge, "k--", label=f"true effect {THETA:g}")
ax["left"].set(title="leftovers after removing x from both", xlabel="treatment leftover", ylabel="outcome leftover")
ax["left"].legend()

bins = np.linspace(min(runs[:, :3].min(), THETA - 0.3), max(runs[:, :3].max(), THETA + 0.3), 60)
for j, (name, color) in enumerate(zip(names, ["C7", "C3", "C2"])):
    ax["hist"].hist(runs[:, j], bins, color=color, alpha=0.65, label=f"{name}: mean {runs[:, j].mean():.2f}")
ax["hist"].axvline(THETA, color="k", ls="--", label="true effect")
ax["hist"].set(title=f"{REPEATS} repeated studies", xlabel="estimated effect", ylabel="studies")
ax["hist"].legend()

print(f"true effect                     {THETA:.2f}")
print(f"no adjustment, one study        {dt @ dy / (dt @ dt):.2f}")
print(f"double ML, one study            {theta_hat:.2f} ± {1.96 * se:.2f}")
for j, name in enumerate(names):
    print(f"{name:<30}  bias {runs[:, j].mean() - THETA:+.3f}, SD {runs[:, j].std():.3f}")
print(f"95% interval covers the truth   {coverage:.1%}")
plt.show()
