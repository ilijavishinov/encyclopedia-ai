"""Novelty, outliers & out-of-distribution detection.

Trains a small ReLU classifier on three classes, then asks four scores whether a cloud of
"strangers" looks familiar: softmax confidence, energy, Mahalanobis distance, nearest neighbours.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp, softmax

# --- knobs (same as on the page) ---------------------------------------
STRANGERS = (3.5, -1.2)    # far: (3.5, -1.2), in the gap: (0, -0.1), beside a class: (1.15, -1.75)
NEIGHBOURS = 10            # k of the nearest-neighbour score
HIDDEN_STRANGERS = 0       # strangers hidden in the reference data (novelty -> outlier detection)
SEED = 1

CENTRES = np.array([[-1.1, -0.7], [1.1, -0.7], [0, 1.15]])
rng = np.random.default_rng(SEED)


def cloud(n):
    y = np.arange(n) % 3
    return CENTRES[y] + rng.normal(0, 0.32, (n, 2)), y


def forward(X):
    """Outputs of every layer: input, hidden 1, hidden 2 (the features), logits."""
    layers = [X]
    for i, (W, b) in enumerate(zip(weights, biases)):
        z = layers[-1] @ W + b
        layers.append(np.maximum(z, 0) if i < 2 else z)
    return layers


# --- train the classifier (Adam, weight decay) --------------------------
X, y = cloud(240)
familiar, y_test = cloud(300)
sizes = [2, 20, 12, 3]
weights = [rng.normal(0, np.sqrt((2 if i < 2 else 1) / a), (a, b)) for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]
biases = [np.zeros(b) for b in sizes[1:]]
params = weights + biases
m, v, step = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params], 0
for epoch in range(50):
    for batch in np.array_split(rng.permutation(240), 15):
        A = forward(X[batch])
        delta, grads = (softmax(A[-1], axis=1) - np.eye(3)[y[batch]]) / len(batch), [None] * 6
        for i in (2, 1, 0):
            grads[i], grads[3 + i] = A[i].T @ delta, delta.sum(0)
            delta = (delta @ weights[i].T) * (A[i] > 0)
        step += 1
        for p, g, mi, vi in zip(params, grads, m, v):
            g = g + 1e-3 * p
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= 0.01 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)

# --- scores: high = familiar --------------------------------------------
strangers = STRANGERS + rng.normal(0, 0.18, (200, 2))
reference = np.vstack([X, STRANGERS + rng.normal(0, 0.18, (HIDDEN_STRANGERS, 2))])
*_, H, logits = forward(reference)
group = np.r_[y, logits[240:].argmax(1)]
means = np.array([H[group == c].mean(0) for c in range(3)])
precision = np.linalg.inv((H - means[group]).T @ (H - means[group]) / len(H) + 0.02 * np.eye(H.shape[1]))


def mahalanobis(h):
    d = h[:, None] - means
    return -np.sqrt(np.einsum("nci,ij,ncj->nc", d, precision, d).min(1))


def nearest_neighbour(h):
    d = np.sqrt(((h[:, None] - H) ** 2).sum(-1))
    return -np.partition(d, NEIGHBOURS - 1, axis=1)[:, NEIGHBOURS - 1]


SCORES = {"softmax": lambda x: softmax(forward(x)[-1], axis=1).max(1),
          "energy": lambda x: logsumexp(forward(x)[-1], axis=1),
          "Mahalanobis": lambda x: mahalanobis(forward(x)[2]),
          f"{NEIGHBOURS}-NN distance": lambda x: nearest_neighbour(forward(x)[2])}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 4, figsize=(12, 6), height_ratios=[1.5, 1], layout="constrained")
gx, gy = np.linspace(-3, 4.8, 130), np.linspace(-3.2, 3, 110)
grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
print(f"classifier accuracy {(forward(familiar)[-1].argmax(1) == y_test).mean():.1%}, "
      f"mean confidence for the strangers {SCORES['softmax'](strangers).mean():.1%}")
for (top, bottom), (name, score) in zip(ax.T, SCORES.items()):
    known, strange = score(familiar), score(strangers)
    threshold = np.quantile(known, 0.05)                             # 95% of familiar points pass
    auroc = ((known[:, None] > strange) + 0.5 * (known[:, None] == strange)).mean()
    passed = (strange >= threshold).mean()
    print(f"{name:<16} AUROC {auroc:.2f}   strangers accepted (FPR95) {passed:.0%}")
    region = score(grid).reshape(110, 130)
    top.contourf(gx, gy, region, levels=[-np.inf, threshold, np.inf], colors=["#fbe3e3", "#e1dbfa"])
    top.contour(gx, gy, region, levels=[threshold], colors="k", linewidths=1.2, linestyles="-")
    top.scatter(*X.T, c=np.array(["C0", "C1", "C2"])[y], s=5)
    top.scatter(*strangers[:80].T, color="C7", s=5)
    top.set(title=f"{name}: AUROC {auroc:.2f}", aspect="equal", xticks=[], yticks=[])
    top.grid(False)
    if name == "softmax":                                            # stretch the region close to 100%
        known, strange, threshold = (-np.log10(np.maximum(1 - s, 1e-9)) for s in (known, strange, threshold))
    low = min(known.min(), max(strange.min(), threshold - 8 * (np.median(known) - threshold)))
    bins = np.linspace(low, max(known.max(), strange.max()), 36)
    bottom.hist(known, bins, color="C6", alpha=0.6, weights=np.full(300, 1 / 3), label="familiar")
    bottom.hist(np.maximum(strange, low), bins, color="C7", alpha=0.6, weights=np.full(200, 0.5), label="strangers")
    bottom.axvline(threshold, color="k", ls="--", lw=1)
    bottom.set(xlabel="number of nines in the confidence" if name == "softmax" else "score", yticks=[])
ax[1, 0].legend()
plt.show()
