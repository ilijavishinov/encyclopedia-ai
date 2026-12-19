"""EM for Gaussian mixtures: soft clustering with elliptical clusters.

Alternates "how likely did each point come from each Gaussian?" (E-step) and
"refit each Gaussian to its weighted points" (M-step), and tracks the log-likelihood.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

# --- knobs (same as on the page) ---------------------------------------
K = 3                  # number of Gaussians, up to 5
DATASET = "stretched"  # stretched, round, overlapping
SEED = 3

CLUSTERS = {           # (points, mean, covariance) of each true cluster
    "stretched": [(90, [-0.5, 0.4], [[0.12, 0.08], [0.08, 0.07]]),
                  (90, [0.45, 0.35], [[0.02, -0.025], [-0.025, 0.06]]),
                  (90, [0.1, -0.55], [[0.15, 0], [0, 0.008]])],
    "round": [(80, [-0.5, 0.4], 0.02 * np.eye(2)), (80, [0.5, 0.4], 0.02 * np.eye(2)),
              (80, [0, -0.5], 0.02 * np.eye(2))],
    "overlapping": [(200, [-0.15, 0], [[0.2, 0.05], [0.05, 0.15]]), (60, [0.45, 0.3], 0.01 * np.eye(2))],
}


def gaussian(X, mean, cov):
    d = X - mean
    q = np.einsum("...i,ij,...j", d, np.linalg.inv(cov), d)          # squared Mahalanobis distance
    return np.exp(-q / 2) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))


def weighted_densities(X, model):
    """One column per Gaussian: mixing weight times density. Their sum is the mixture density."""
    return np.stack([w * gaussian(X, m, S) for w, m, S in zip(*model)], -1)


def e_step(X, model):
    """Responsibilities: each Gaussian's share of the density at each point."""
    p = weighted_densities(X, model)
    return p / (p.sum(1, keepdims=True) + 1e-300)


def m_step(X, resp):
    """Weighted versions of the usual mean and covariance formulas."""
    size = resp.sum(0) + 1e-9                                        # effective number of points
    means = resp.T @ X / size[:, None]
    covs = []
    for k, mean in enumerate(means):
        d = X - mean
        covs.append((resp[:, k, None] * d).T @ d / size[k] + 1e-4 * np.eye(2))   # never collapse to a point
    return size / len(X), means, np.array(covs)


def log_likelihood(X, model):
    return np.mean(np.log(weighted_densities(X, model).sum(1) + 1e-300))


# --- run EM -------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = np.vstack([rng.multivariate_normal(mean, cov, n) for n, mean, cov in CLUSTERS[DATASET]])
# start: equal weights, small round Gaussians centred on random data points
model = np.full(K, 1 / K), X[rng.choice(len(X), K, replace=False)], np.array([0.05 * np.eye(2)] * K)

history, models = [], [model]
while len(history) < 1000:
    model = m_step(X, e_step(X, model))
    models.append(model)
    history.append(log_likelihood(X, model))
    if len(history) > 2 and abs(history[-1] - history[-2]) < 1e-6:
        break

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 8.4), layout="constrained")
palette = np.array([to_rgb(c) for c in ["C0", "C1", "C2", "C6", "C4"][:K]])
g = np.linspace(-1.5, 1.5, 150)
grid = np.stack(np.meshgrid(g, g), -1)
circle = np.stack([np.cos(t := np.linspace(0, 2 * np.pi, 100)), np.sin(t)])
last = len(history)
for a, step in zip(axes.flat, [0, min(5, last), last]):
    weights, means, covs = models[step]
    a.contourf(g, g, weighted_densities(grid, models[step]).sum(-1), 12, cmap="Blues", alpha=0.45)
    # colour of a point = mix of the Gaussians' colours, by responsibility
    a.scatter(*X.T, s=14, color=np.clip(e_step(X, models[step]) @ palette, 0, 1), edgecolor="white", lw=0.3)
    for w, m, S, c in zip(weights, means, covs, palette):
        ring = np.linalg.cholesky(S) @ circle                        # points at 1 standard deviation
        a.plot(*(m[:, None] + ring), color=c, lw=2.2)
        a.plot(*(m[:, None] + 2 * ring), color=c, lw=1.3, ls="--")
        a.annotate(f"π = {w:.2f}", m, ha="center", va="center", weight="bold", fontsize=9,
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    a.set(title=f"iteration {step}: log-likelihood {log_likelihood(X, models[step]):.3f}", aspect="equal",
          xlim=(-1.5, 1.5), ylim=(-1.4, 1.4))
    a.grid(False)
axes[0, 0].plot([], [], color="0.4", lw=2.2, label="1σ")
axes[0, 0].plot([], [], color="0.4", lw=1.3, ls="--", label="2σ")
axes[0, 0].legend(loc="lower left")
axes[1, 1].plot(range(1, last + 1), history, "o-", ms=3.5)
axes[1, 1].set(title="it never goes down", xlabel="iteration", ylabel="log-likelihood per point")

print(f"log-likelihood per point  {history[-1]:.4f} after {last} iterations (first: {history[0]:.4f})")
for k, (w, m, S) in enumerate(zip(*model), 1):
    print(f"Gaussian {k}: weight {w:.2f}, mean ({m[0]:+.2f}, {m[1]:+.2f}), "
          f"widths {np.sqrt(S[0, 0]):.2f} x {np.sqrt(S[1, 1]):.2f}, correlation {S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]):+.2f}")
plt.show()
