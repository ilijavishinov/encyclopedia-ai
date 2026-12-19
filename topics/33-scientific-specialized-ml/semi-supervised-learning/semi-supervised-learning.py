"""Semi-supervised learning in the style of FixMatch.

A small network sees a few labelled and many unlabelled points. Where it is confident about
a slightly moved point, it must give the same answer for a strongly moved one.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "moons"            # moons (gap between the classes), nogap (border through the crowd)
LABELS_PER_CLASS = 3
THRESHOLD = 0.9           # tau: keep only pseudo-labels with at least this confidence
UNLABELLED_WEIGHT = 1.0   # lambda_u
STRONG = 0.16             # size of the strong jitter; try 0.02
SEED = 1
DRAWS = 8                 # different choices of the labelled points
STEPS, UNLABELLED, TEST, WEAK, HIDDEN = 1500, 500, 2000, 0.02, 20


def make_data(n, rng):
    if DATA == "nogap":
        X = rng.normal(0, 0.42, (n, 2))
        return X, (X[:, 0] + 0.6 * X[:, 1] > 0.12).astype(int)
    y, t = np.arange(n) % 2, np.pi * rng.random(n)
    X = np.c_[np.where(y, 1 - np.cos(t), np.cos(t)) - 0.5, np.where(y, 0.5 - np.sin(t), np.sin(t)) - 0.25]
    return 0.85 * X + rng.normal(0, 0.09, (n, 2)), y


def new_network(rng):
    sizes = [2, HIDDEN, HIDDEN, 1]
    return [[1.6 * rng.normal(0, a**-0.5, (b, a)).T, np.zeros(b)] for a, b in zip(sizes, sizes[1:])]


def forward(net, X):
    """Activations of every layer; the last one is the score (logit) of class B."""
    layers = [X]
    for i, (W, b) in enumerate(net):
        z = layers[-1] @ W + b
        layers.append(z if i == 2 else np.tanh(z))
    return layers


def probability(net, X):
    return 1 / (1 + np.exp(-np.clip(forward(net, X)[-1][:, 0], -40, 40)))


def train_step(net, memory, X, y, weight, step):
    """One Adam step on the weighted cross-entropy."""
    layers = forward(net, X)
    p = 1 / (1 + np.exp(-np.clip(layers[-1][:, 0], -40, 40)))
    delta, rate = (weight * (p - y))[:, None], 0.01 * (1 - 0.9 * step / STEPS)
    grads = []
    for i in (2, 1, 0):
        grads.insert(0, [layers[i].T @ delta + 1e-4 * net[i][0], delta.sum(0)])
        if i:
            delta = (delta @ net[i][0].T) * (1 - layers[i]**2)
    for layer, g, (m, v) in zip(net, grads, memory):
        for k in (0, 1):
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k]**2
            layer[k] = layer[k] - rate * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)


def train(X, y, pool, use_unlabelled, seed):
    rng, B, U = np.random.default_rng(seed), 8, 32
    net = new_network(rng)
    memory = [([0, 0], [0, 0]) for _ in net]
    by_class = [np.flatnonzero(y == c) for c in (0, 1)]
    for step in range(1, STEPS + 1):
        i = np.r_[rng.choice(by_class[0], B // 2), rng.choice(by_class[1], B // 2)]
        batch, target, weight = X[i] + rng.normal(0, WEAK, (B, 2)), y[i], np.full(B, 1 / B)
        if use_unlabelled:
            u = pool[rng.integers(len(pool), size=U)]
            p = probability(net, u + rng.normal(0, WEAK, u.shape))         # answer for the weakly moved point
            sure = np.maximum(p, 1 - p) >= THRESHOLD
            batch = np.r_[batch, u + rng.normal(0, STRONG, u.shape)]       # must also hold for the strongly moved one
            target = np.r_[target, p > 0.5]
            weight = np.r_[weight, UNLABELLED_WEIGHT * sure / U]
        train_step(net, memory, batch, target, weight, step)
    return net


# --- compute ------------------------------------------------------------
data = np.random.default_rng(SEED)
pool, pool_class = make_data(UNLABELLED, data)            # pool_class is hidden from the method
X_test, y_test = make_data(TEST, data)
results = []
for d in range(DRAWS):
    rng = np.random.default_rng([SEED, d])
    i = np.r_[[rng.choice(np.flatnonzero(pool_class == c), LABELS_PER_CLASS, replace=False) for c in (0, 1)]].ravel()
    nets = [train(pool[i], pool_class[i], pool, use, [SEED, d]) for use in (False, True)]
    results.append([np.mean((probability(n, X_test) > 0.5) == y_test) for n in nets] + [i, nets])
before, after = np.array([r[:2] for r in results]).T

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), width_ratios=[1.3, 1], layout="constrained")
show = int(np.argsort(after - before)[DRAWS // 2])         # a typical draw: the median gain
i, (plain, semi) = results[show][2:]
gx, gy = np.linspace(-1.3, 1.3, 130), np.linspace(-1.1, 1.1, 110)
grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
p = probability(semi, pool)
for mask, color, label in [(np.maximum(p, 1 - p) < THRESHOLD, "0.6", "below the threshold"),
                           (p <= 1 - THRESHOLD, "C0", "pseudo-label A"), (p >= THRESHOLD, "C1", "pseudo-label B")]:
    left.plot(*pool[mask].T, ".", color=color, ms=5, alpha=0.7, label=label)
for c, color in [(0, "C0"), (1, "C1")]:
    mine = i[pool_class[i] == c]
    left.plot(*pool[mine].T, "o", color=color, mec="k", mew=2, ms=11)
for net, style, label in [(plain, "--", "border, labels only"), (semi, "-", "border, with unlabelled points")]:
    left.contour(gx, gy, probability(net, grid).reshape(110, 130), levels=[0.5], colors="k", linestyles=style)
    left.plot([], [], "k" + style, label=label)
left.set(title="a typical draw (black rings = labelled)", xlabel="feature 1", ylabel="feature 2")
left.legend(fontsize=7.5, loc="lower left", frameon=True)
for d in range(DRAWS):
    right.plot([0, 1], [before[d], after[d]], "o-", color="C2" if after[d] >= before[d] else "C7")
right.plot([0, 1], [before.mean(), after.mean()], "k", lw=4, label="average")
right.set(title=f"{DRAWS} choices of the labelled points", xticks=[0, 1], xlim=(-0.2, 1.2), ylabel="test accuracy",
          xticklabels=["labels only", "+ unlabelled"])
right.legend(loc="lower right")

print(f"labels only              {before.mean():.1%} on average, from {before.min():.0%} to {before.max():.0%}")
print(f"with unlabelled points   {after.mean():.1%} on average, from {after.min():.0%} to {after.max():.0%}")
print(f"better in {np.sum(after > before + 0.005)}, worse in {np.sum(after < before - 0.005)} of {DRAWS} draws")
plt.show()
