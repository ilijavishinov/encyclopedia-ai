"""Anomaly detection: Isolation Forest, Local Outlier Factor and Mahalanobis distance.

Scores the same points with three detectors, flags the most anomalous fraction and
counts how many of the six planted outliers each one catches.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "two"        # two (clusters), dense+sparse, banana
CONTAMINATION = 0.06   # fraction of the points that is flagged
LOF_K = 12             # neighbours used by the Local Outlier Factor
SEED = 2
TREES, SUBSAMPLE = 100, 128

OUTLIERS = {"two": [[0, 0], [0.1, 0.12], [-0.1, -0.1], [1.1, 0.9], [-1.1, -0.8], [0.05, -0.05]],
            "dense+sparse": [[-0.5, 0.25], [-0.25, -0.15], [-0.75, -0.2], [1.2, 1.0], [-1.1, 0.9], [-0.5, -0.27]],
            "banana": [[0, -0.3], [0.1, -0.1], [-0.15, -0.2], [1.2, 0.9], [-1.2, 0.9], [0, 0.95]]}


def make_data(rng):
    """Normal points first, the six planted outliers last."""
    if DATASET == "two":
        normal = [rng.normal([-0.6, 0.3], 0.15, (140, 2)), rng.normal([0.6, -0.3], 0.15, (140, 2))]
    elif DATASET == "dense+sparse":
        normal = [rng.normal([-0.5, 0], 0.06, (200, 2)), rng.normal([0.5, 0], 0.3, (80, 2))]
    else:
        t = rng.uniform(0, np.pi, 280)
        normal = [0.8 * np.c_[np.cos(t), np.sin(t)] - [0, 0.4] + rng.normal(0, 0.07, (280, 2))]
    return np.vstack([*normal, OUTLIERS[DATASET]])


def average_path(n):
    """c(n): mean number of random cuts to isolate one of n points."""
    return 2 * (np.log(n - 1) + 0.5772) - 2 * (n - 1) / n if n > 2 else float(n == 2)


def path_lengths(sample, points, depth, rng):
    """Grow one random tree on the sample and follow the points down at the same time."""
    f = rng.integers(2)                                        # random feature
    low, high = (sample[:, f].min(), sample[:, f].max()) if len(sample) > 1 else (0, 0)
    if depth == np.ceil(np.log2(SUBSAMPLE)) or high - low < 1e-12:
        return np.full(len(points), depth + average_path(len(sample)))
    cut = rng.uniform(low, high)                               # random cut between the extremes
    length, left = np.zeros(len(points)), points[:, f] < cut
    in_left = sample[:, f] < cut
    length[left] = path_lengths(sample[in_left], points[left], depth + 1, rng)
    length[~left] = path_lengths(sample[~in_left], points[~left], depth + 1, rng)
    return length


def isolation_forest(X, points, rng):
    trees = [path_lengths(X[rng.choice(len(X), SUBSAMPLE, replace=False)], points, 0, rng) for _ in range(TREES)]
    return 2 ** (-np.mean(trees, axis=0) / average_path(SUBSAMPLE))


def local_outlier_factor(X, points, k):
    def neighbours(A, skip):                                   # skip = 1 leaves out the point itself
        D = np.linalg.norm(A[:, None] - X, axis=-1)
        index = np.argsort(D, axis=1, kind="stable")[:, skip:k + skip]
        return index, np.take_along_axis(D, index, 1)

    index, dist = neighbours(X, 1)
    radius = dist[:, -1]                                       # distance to the k-th neighbour
    density = 1 / (np.maximum(radius[index], dist).mean(1) + 1e-12)
    # Score every position as if it were a new point, so that the dots agree with the background.
    # (The textbook score of a data point leaves the point itself out here too; it is slightly larger.)
    index, dist = neighbours(points, 0)
    own = 1 / (np.maximum(radius[index], dist).mean(1) + 1e-12)
    return density[index].mean(1) / own


def mahalanobis(X, points):
    d = points - X.mean(0)
    return np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(np.cov(X.T, bias=True)), d))


# --- compute and draw ---------------------------------------------------
rng = np.random.default_rng(SEED)
X = make_data(rng)
planted = np.arange(len(X)) >= len(X) - 6
gx, gy = np.linspace(-1.4, 1.4, 70), np.linspace(-1.25, 1.25, 62)
grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
both = np.vstack([X, grid])                                    # score the data and the background together
detectors = {"Isolation Forest": isolation_forest(X, both, rng),
             f"Local Outlier Factor (k = {LOF_K})": local_outlier_factor(X, both, LOF_K),
             "Mahalanobis distance": mahalanobis(X, both)}
n_flag = max(1, round(CONTAMINATION * len(X)))

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
print(f"{n_flag} of {len(X)} points are flagged; 6 outliers were planted")
for ax, (name, score) in zip(axes, detectors.items()):
    data, field = score[:len(X)], score[len(X):].reshape(62, 70)
    threshold = np.sort(data)[-n_flag]
    flagged = data >= threshold
    caught = (flagged & planted).sum()
    ax.contourf(gx, gy, np.clip(field, data.min(), data.max()), 14, cmap="Oranges", alpha=0.6)
    ax.contour(gx, gy, field, [threshold], colors="k", linestyles="--", linewidths=1.2)
    for group, size, edge, width in [(~planted, 12, "white", 0.3), (planted, 60, "k", 1.5)]:
        ax.scatter(*X[group].T, s=size, color=np.where(flagged[group], "C1", "C0"), edgecolor=edge, lw=width)
    ax.set(title=f"{name}\ncaught {caught} of 6", aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.25, 1.25))
    ax.grid(False)
    print(f"{name:<30} caught {caught} of 6, precision {caught / flagged.sum():.0%}, threshold score {threshold:.3f}")
for label, style in [("flagged", dict(color="C1")), ("considered normal", dict(color="C0")),
                     ("planted outlier", dict(color="white", edgecolor="k", lw=1.5, s=60))]:
    axes[1].scatter([], [], label=label, **style)
axes[1].plot([], [], "k--", lw=1.2, label="threshold")
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4)
plt.show()
