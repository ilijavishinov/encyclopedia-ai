"""Few-shot learning: prototypical networks.

Learns a linear embedding by episodes on 20 base classes, then recognises new
classes from a few examples by the nearest prototype. Compared with the nearest
single example, with raw features, and with a classifier fitted from scratch.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPISODES = 200       # training episodes on the base classes, 0 to 200
SHOTS = 2            # labelled examples per new class, 1 to 10
WAYS = 5             # number of new classes, 2 to 8
NUISANCE = 2.0       # strength of the 8 meaningless features, 0 to 4
SEED = 3

FEATURES, QUERIES, TEST_EPISODES, SHOT_LIST = 10, 12, 400, [1, 2, 3, 5, 7, 10]
rng = np.random.default_rng(SEED)
rotation = np.linalg.qr(rng.normal(size=(FEATURES, FEATURES)))[0]   # hides which features matter


def new_classes(n):
    return rng.normal(0, 2, (n, 2))                  # class centres in the two meaningful features


def sample(centres, n):
    """n examples per class: 2 meaningful + 8 nuisance features, then rotated. (classes, n, features)"""
    hidden = rng.normal(0, NUISANCE, (len(centres), n, FEATURES))
    hidden[..., :2] = centres[:, None] + rng.normal(0, 0.6, (len(centres), n, 2))
    return hidden @ rotation.T


def softmax(scores):
    e = np.exp(scores - scores.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def train_embedding(episodes):
    """Episodic training of z = W x with a softmax over negative squared distances to the prototypes."""
    base, W = new_classes(20), rng.normal(0, 0.3, (2, FEATURES))
    for _ in range(episodes):
        classes = base[rng.permutation(20)[:5]]
        prototypes = sample(classes, 5).mean(1)
        queries = sample(classes, 5).reshape(-1, FEATURES)
        target = np.repeat(np.eye(5), 5, axis=0)
        gap = queries[:, None] - prototypes                       # (25 queries, 5 classes, features)
        z = gap @ W.T
        p = softmax(-(z**2).sum(-1))
        # the score of class k is -|W gap_k|^2, its gradient is -2 (W gap_k) gap_k'
        gradient = np.einsum("qk,qka,qkf->af", -2 * (p - target) / 25, z, gap)
        W = W - 0.02 * gradient
    return W


def nearest(x, points):
    """Squared distances from every x to every point: (..., points)."""
    return ((x[..., None, :] - points)**2).sum(-1)


def ridge_classifier(support):
    """A linear classifier fitted from scratch to the shots: one weight per feature and class."""
    ways, shots, _ = support.shape
    X = np.c_[np.ones(ways * shots), support.reshape(-1, FEATURES)]
    one_hot = np.repeat(np.eye(ways), shots, axis=0)
    B = np.linalg.solve(X.T @ X + np.eye(FEATURES + 1), X.T @ one_hot)
    return lambda x: B[0] + x @ B[1:]


def accuracies(W):
    """Average accuracy on many episodes with new classes, for every method and number of shots."""
    hits = np.zeros((4, len(SHOT_LIST)))
    answer = np.arange(WAYS)[:, None]
    for _ in range(TEST_EPISODES):
        classes = new_classes(WAYS)
        support, query = sample(classes, 10), sample(classes, 4)
        zs, zq = support @ W.T, query @ W.T
        for i, k in enumerate(SHOT_LIST):
            closest = nearest(zq, zs[:, :k].reshape(-1, 2)).argmin(-1) // k     # class of the nearest example
            guesses = [nearest(zq, zs[:, :k].mean(1)).argmin(-1), closest,
                       nearest(query, support[:, :k].mean(1)).argmin(-1),
                       ridge_classifier(support[:, :k])(query).argmax(-1)]
            hits[:, i] += [np.mean(g == answer) for g in guesses]
    return hits / TEST_EPISODES


# --- compute ------------------------------------------------------------
W = train_embedding(EPISODES)
accuracy = accuracies(W)
classes = new_classes(WAYS)                                       # one episode to draw
support, query = sample(classes, SHOTS), sample(classes, QUERIES)
zs, zq = support @ W.T, query @ W.T
prototypes = zs.mean(1)
right = (nearest(zq, prototypes).argmin(-1) == np.arange(WAYS)[:, None]).mean()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["raw", "embedded"], ["curve", "curve"]], figsize=(9, 8),
                             height_ratios=[1.35, 1],
                             layout="constrained")
for name, s, q in [("raw", support, query), ("embedded", zs, zq)]:
    for k in range(WAYS):
        ax[name].scatter(*q[k, :, :2].T, s=10, alpha=0.5, color=f"C{k}")
        ax[name].scatter(*s[k, :, :2].T, s=55, color=f"C{k}", edgecolor="white")
ax["raw"].set(title="two of the ten raw features", xlabel="feature 1", ylabel="feature 2")
x_range, y_range = ax["embedded"].get_xlim(), ax["embedded"].get_ylim()
gx, gy = np.meshgrid(np.linspace(*x_range, 300), np.linspace(*y_range, 300))
region = nearest(np.stack([gx, gy], -1), prototypes).argmin(-1)
ax["embedded"].contourf(gx, gy, region, levels=np.arange(WAYS + 1) - 0.5,
                        colors=[f"C{k}" for k in range(WAYS)], alpha=0.15)
ax["embedded"].scatter(*prototypes.T, marker="x", s=90, color="k", lw=2.5, zorder=3)
ax["embedded"].set(title=f"learned embedding: {right:.0%} of the small dots right", xlabel="embedding 1",
                   ylabel="embedding 2")
ax["embedded"].grid(False)
names = ["embedding + prototypes", "embedding + nearest example", "raw features + prototypes",
         "linear classifier from scratch"]
for name, values, color in zip(names, accuracy, ["C0", "C2", "C1", "C6"]):
    ax["curve"].plot(SHOT_LIST, values, "o-", color=color, ms=4, label=name)
ax["curve"].axhline(1 / WAYS, color="0.5", ls="--", label="chance")
ax["curve"].set(title=f"accuracy on {WAYS} new classes, average of {TEST_EPISODES} episodes",
                xlabel="shots K",
                ylabel="accuracy", ylim=(0, 1), xticks=SHOT_LIST)
ax["curve"].legend(ncols=3, loc="lower right")

print(f"accuracy on {WAYS} new classes after {EPISODES} training episodes")
print("shots" + " " * 26 + "".join(f"{k:>6}" for k in SHOT_LIST))
for name, values in zip(names, accuracy):
    print(f"{name:<31}" + "".join(f"{v:6.0%}" for v in values))
plt.show()
