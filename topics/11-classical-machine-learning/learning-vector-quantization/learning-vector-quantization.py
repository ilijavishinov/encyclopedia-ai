"""Learning vector quantization.

A few prototypes per class move toward examples of their own class and away from
others. New points get the label of the nearest prototype.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "islands"       # islands, moons, ring
RULE = "LVQ1"             # LVQ1, LVQ2.1, GLVQ
PROTOTYPES_PER_CLASS = 2
LEARNING_RATE = 0.1       # shrinks linearly to 0
STEPS = 6000
N = 300
SEED = 1

rng = np.random.default_rng(SEED)


def sample(n):
    if DATASET == "islands":
        y = np.arange(n) % 3
        centres = np.array([[[-0.65, 0.5], [0.62, -0.45]], [[0.0, 0.62], [-0.05, -0.5]], [[0.68, 0.5], [-0.65, -0.35]]])
        return centres[y, np.arange(n) // 3 % 2] + rng.normal(0, 0.16, (n, 2)), y
    y = np.arange(n) % 2
    if DATASET == "moons":
        t = rng.uniform(0, np.pi, n)
        x1, x2 = np.where(y, 1 - np.cos(t), np.cos(t)), np.where(y, 0.5 - np.sin(t), np.sin(t))
        return 0.85 * np.c_[x1 - 0.5, x2 - 0.25] + rng.normal(0, 0.12, (n, 2)), y
    t, r = rng.uniform(0, 2 * np.pi, n), np.where(y, 0.3, 0.8)
    return np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, 0.12, (n, 2)), y


def nearest_label(points, prototypes, labels):
    return labels[((points[:, None] - prototypes) ** 2).sum(-1).argmin(1)]


def update(x, label, rate):
    """Move the prototypes W (in place) after seeing one example."""
    d = ((W - x) ** 2).sum(1)
    if RULE == "LVQ1":                          # only the winner moves
        j = d.argmin()
        W[j] += (rate if C[j] == label else -rate) * (x - W[j])
    elif RULE == "LVQ2.1":                      # the two nearest move, if one is right and one is wrong
        a, b = d.argsort()[:2]
        near_the_border = np.sqrt(d[a] / d[b]) > 0.7 / 1.3
        if (C[a] == label) != (C[b] == label) and near_the_border:
            for j in (a, b):
                W[j] += (rate if C[j] == label else -rate) * (x - W[j])
    else:                                       # GLVQ: gradient of sigmoid(2 (d+ - d-) / (d+ + d-))
        right = np.where(C == label, d, np.inf).argmin()
        wrong = np.where(C != label, d, np.inf).argmin()
        total = d[right] + d[wrong]
        f = 1 / (1 + np.exp(-2 * (d[right] - d[wrong]) / total))
        slope = 2 * f * (1 - f)
        pull, push = rate * slope * 2 * d[wrong] / total**2, rate * slope * 2 * d[right] / total**2
        W[right] += min(1, pull) * (x - W[right])
        W[wrong] -= min(0.5, push) * (x - W[wrong])


X, y = sample(N)
X_test, y_test = sample(3000)
means = np.array([X[y == k].mean(0) for k in np.unique(y)])
C = np.repeat(np.unique(y), PROTOTYPES_PER_CLASS)
W = means[C] + rng.normal(0, 0.12, (len(C), 2))  # a poor start: everybody near the class mean

path, history = [W.copy()], []
for t in range(STEPS):
    if t % N == 0:
        order = rng.permutation(N)
    i = order[t % N]
    update(X[i], y[i], LEARNING_RATE * (1 - t / STEPS))
    if t % 50 == 0:
        path.append(W.copy())
        history.append((t + 1, np.mean(nearest_label(X_test, W, C) == y_test)))
path = np.array(path)
accuracy = np.mean(nearest_label(X_test, W, C) == y_test)
one_nn = np.mean(nearest_label(X_test, X, y) == y_test)
mean_only = np.mean(nearest_label(X_test, means, np.unique(y)) == y_test)

# --- draw ---------------------------------------------------------------
palette = plt.matplotlib.colors.ListedColormap(["C0", "C1", "C6"][: len(means)])
style = dict(cmap=palette, vmin=-0.5, vmax=len(means) - 0.5)
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.4), width_ratios=[1.25, 1], layout="constrained")
gx, gy = np.meshgrid(np.linspace(-1.2, 1.2, 240), np.linspace(-1.1, 1.1, 220))
cells = nearest_label(np.c_[gx.ravel(), gy.ravel()], W, C).reshape(gx.shape)
left.imshow(cells, origin="lower", extent=(-1.2, 1.2, -1.1, 1.1), alpha=0.3, **style)
left.scatter(*X.T, c=y, s=9, **style)
for j in range(len(W)):
    left.plot(*path[:, j].T, color="k", lw=1, alpha=0.6)
left.scatter(*W.T, c=C, s=130, edgecolor="k", lw=2, zorder=3, **style)
left.set(title=f"{RULE}: prototypes, their paths and their cells", xlim=(-1.2, 1.2), ylim=(-1.1, 1.1))
left.grid(False)
right.plot(*np.array(history).T, "C7", label=RULE)
right.axhline(one_nn, color="C2", ls="--", label=f"1-NN, stores all {N}")
right.axhline(mean_only, color="C3", ls="--", label="nearest class mean")
right.set(title="accuracy on new points", xlabel="examples seen", ylim=(0, 1.02))
right.legend(loc="lower right")

print(f"{RULE} with {len(W)} prototypes   {accuracy:.1%}")
print(f"1-NN with {N} examples     {one_nn:.1%}")
print(f"nearest class mean         {mean_only:.1%}")
plt.show()
