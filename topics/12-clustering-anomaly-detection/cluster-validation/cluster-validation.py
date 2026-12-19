"""Cluster validation: silhouette, Davies-Bouldin, gap statistic, ARI.

Runs k-means for k = 1..10, scores every result with four internal indices and one
external index, and draws the silhouette plot for one k.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "clear"   # clear, overlapping, pairs, moons, uniform
K = 4               # clusters in the scatter and silhouette plots
SEED = 1
N, K_MAX, REFERENCES = 200, 10, 12

CENTRES = {"clear": ([(-0.7, 0.6), (0.7, 0.65), (-0.6, -0.6), (0.65, -0.55)], 0.14),
           "overlapping": ([(-0.42, 0.4), (0.42, 0.4), (-0.42, -0.4), (0.42, -0.4)], 0.24),
           "pairs": ([(-0.8, 0.2), (-0.8, -0.22), (0.8, 0.22), (0.8, -0.2)], 0.09)}


def make_data(rng):
    if DATASET in CENTRES:
        centres, sd = CENTRES[DATASET]
        truth = np.arange(N) % 4
        return np.array(centres)[truth] + rng.normal(0, sd, (N, 2)), truth
    if DATASET == "moons":
        truth, t = np.arange(N) % 2, rng.uniform(0, np.pi, N)
        sign = 1 - 2 * truth
        arcs = np.c_[sign * (np.cos(t) - 0.5), sign * (np.sin(t) - 0.25)]
        return 0.85 * arcs + rng.normal(0, 0.06, (N, 2)), truth
    return rng.uniform([-1, -0.9], [1, 0.9], (N, 2)), np.zeros(N, int)


def k_means(X, k, rng, starts):
    """Best of several k-means++ starts: (within-cluster sum of squares, labels)."""
    best = (np.inf, None)
    for _ in range(starts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:
            d = ((X[:, None] - C) ** 2).sum(-1).min(1)
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        previous = np.inf
        while True:
            d = ((X[:, None] - C) ** 2).sum(-1)
            label, W = d.argmin(1), d.min(1).sum()
            if W > previous - 1e-9:
                break
            previous = W
            C = np.array([X[label == j].mean(0) if (label == j).any() else C[j] for j in range(k)])
        best = min(best, (W, label), key=lambda pair: pair[0])
    return best


def silhouette(D, label):
    member = np.eye(label.max() + 1)[label]
    size = member.sum(0)
    total = D @ member                              # summed distance from each point to each cluster
    own = np.arange(len(D)), label
    a = total[own] / np.maximum(size[label] - 1, 1)
    others = total / size
    others[own] = np.inf
    b = others.min(1)
    return np.where(size[label] > 1, (b - a) / np.maximum(a, b), 0)


def davies_bouldin(X, label):
    k = label.max() + 1
    C = np.array([X[label == j].mean(0) for j in range(k)])
    width = np.array([np.linalg.norm(X[label == j] - C[j], axis=1).mean() for j in range(k)])
    apart = np.linalg.norm(C[:, None] - C, axis=-1) + np.diag(np.full(k, np.inf))
    return ((width[:, None] + width) / apart).max(1).mean()


def calinski_harabasz(X, label):
    k = label.max() + 1
    within = sum(((X[label == j] - X[label == j].mean(0)) ** 2).sum() for j in range(k))
    total = ((X - X.mean(0)) ** 2).sum()
    return (total - within) / (k - 1) / (within / (len(X) - k))


def adjusted_rand(a, b):
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    pairs = lambda m: (m * (m - 1) / 2).sum()
    rows, cols = pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * cols / pairs(np.array([len(a)]))
    top = (rows + cols) / 2
    return 0.0 if top == expected else (pairs(table) - expected) / (top - expected)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X, truth = make_data(rng)
D = np.linalg.norm(X[:, None] - X, axis=-1)
ks = np.arange(1, K_MAX + 1)
fits = {k: k_means(X, k, rng, 8) for k in ks}
score = {name: np.full(K_MAX + 1, np.nan) for name in ["silhouette", "Davies-Bouldin", "Calinski-Harabasz", "gap", "ARI"]}
error = np.zeros(K_MAX + 1)
references = [rng.uniform(X.min(0), X.max(0), X.shape) for _ in range(REFERENCES)]   # data without clusters
for k, (W, label) in fits.items():
    log_w = [np.log(k_means(ref, k, rng, 2)[0]) for ref in references]
    score["gap"][k] = np.mean(log_w) - np.log(W)
    error[k] = np.std(log_w) * np.sqrt(1 + 1 / REFERENCES)
    if k > 1:
        score["silhouette"][k] = silhouette(D, label).mean()
        score["Davies-Bouldin"][k] = davies_bouldin(X, label)
        score["Calinski-Harabasz"][k] = calinski_harabasz(X, label)
        score["ARI"][k] = adjusted_rand(label, truth)
best = {name: int(np.nanargmax(v)) for name, v in score.items()}
best["Davies-Bouldin"] = int(np.nanargmin(score["Davies-Bouldin"]))
# gap rule: the smallest k that is within one standard error of k + 1
gap = score["gap"]
best["gap"] = next((k for k in ks[:-1] if gap[k] >= gap[k + 1] - error[k + 1]), K_MAX)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data", "sil", "sil"], ["silhouette", "Davies-Bouldin", "gap", "ARI"]],
                             figsize=(10, 6.5), height_ratios=[1.5, 1], layout="constrained")
label, s = fits[K][1], silhouette(D, fits[K][1])
ax["data"].scatter(*X.T, c=[f"C{j}" for j in label], s=14)
ax["data"].set(title=f"k-means with k = {K}", aspect="equal")
y = 0
for j in range(K):
    values = np.sort(s[label == j])
    ax["sil"].barh(np.arange(y, y + len(values)), values, 1, color=f"C{j}")
    y += len(values) + 4
ax["sil"].axvline(s.mean(), color="k", ls="--", lw=1)
ax["sil"].set(title=f"silhouette plot, average {s.mean():.2f}", yticks=[], xlabel="s(i)")
for name in ["silhouette", "Davies-Bouldin", "gap", "ARI"]:
    ax[name].errorbar(range(K_MAX + 1), score[name], error if name == "gap" else None, fmt="o-", ms=4)
    ax[name].axvline(best[name], color="C2", lw=7, alpha=0.3)
    ax[name].set(title=f"{name}: k = {best[name]}", xlabel="k", xticks=[2, 4, 6, 8, 10])

for name, v in score.items():
    print(f"{name:<18} best k = {best[name]:<3} at k = {K}: {v[K]:.2f}")
if truth.any():
    print(f"the true labels themselves: silhouette {silhouette(D, truth).mean():.2f}, "
          f"Davies-Bouldin {davies_bouldin(X, truth):.2f}")
plt.show()
