"""Label smoothing & mixup.

Trains the same small network twice on noisy labels: once with hard 0/1 targets,
once with softer targets. Then compares how confident and how right they are.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPSILON = 0.1        # label smoothing, 0 to 0.5
ALPHA = 0.0          # mixup strength (0 = off), e.g. 0.2 or 1.0
LABEL_NOISE = 0.1    # share of training labels replaced by a random class
STEPS = 800
SEED = 1

CLASSES, HIDDEN, N_TRAIN, BATCH = 3, 24, 90, 30
CENTERS = np.array([[-0.5, -0.3], [0.5, -0.3], [0.0, 0.55]])
rng = np.random.default_rng(SEED)


def make_data(n):
    y = np.arange(n) % CLASSES
    return CENTERS[y] + 0.36 * rng.normal(size=(n, 2)), y


def soften(x, onehot, rng, epsilon, alpha):
    """The whole method: blend pairs of examples (mixup), then move a share epsilon to a uniform guess."""
    if alpha > 0:
        lam = rng.beta(alpha, alpha, size=(len(x), 1))
        partner = rng.permutation(len(x))
        x = lam * x + (1 - lam) * x[partner]
        onehot = lam * onehot + (1 - lam) * onehot[partner]
    return x, (1 - epsilon) * onehot + epsilon / CLASSES


def forward(weights, x):
    layers = [x]
    for i, (W, b) in enumerate(weights):
        z = layers[-1] @ W + b
        layers.append(z if i == len(weights) - 1 else np.tanh(z))
    return layers


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train(x, y, epsilon, alpha):
    """Adam on the cross-entropy with soft targets. The same seed for both runs: same start, same batches."""
    r = np.random.default_rng(SEED + 100)
    sizes = [2, HIDDEN, HIDDEN, CLASSES]
    weights = [[r.normal(0, (1 if i else 2.5) / np.sqrt(a), (a, b)), r.normal(0, 0 if i else 1.5, b)]
               for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]
    params = [p for layer in weights for p in layer]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    onehot = np.eye(CLASSES)[y]
    for step in range(1, STEPS + 1):
        batch = r.integers(0, len(x), BATCH)
        xb, target = soften(x[batch], onehot[batch], np.random.default_rng(step), epsilon, alpha)
        layers = forward(weights, xb)
        delta = (softmax(layers[-1]) - target) / BATCH     # d loss / d logits, also for soft targets
        grads = []
        for i in (2, 1, 0):
            grads = [layers[i].T @ delta, delta.sum(0)] + grads
            delta = (delta @ weights[i][0].T) * (1 - layers[i]**2)
        for p, g, mi, vi in zip(params, grads, m, v):
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= 0.01 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    return weights


def measure(weights):
    p = softmax(forward(weights, X_test)[-1])
    confidence, correct = p.max(1), p.argmax(1) == y_test
    which = np.minimum((confidence * 10).astype(int), 9)
    bins = np.array([(np.sum(which == b), confidence[which == b].mean(), correct[which == b].mean())
                     for b in range(10) if (which == b).sum() >= 15])
    z = forward(weights, X)[-1]
    own = z[np.arange(len(y)), y]
    return {"accuracy": correct.mean(), "confidence": confidence.mean(),
            "calibration error": np.sum(bins[:, 0] * abs(bins[:, 1] - bins[:, 2])) / len(y_test),
            "log loss": -np.log(p[np.arange(len(y_test)), y_test]).mean(),
            "score gap": np.mean(own - (z.sum(1) - own) / 2)}, bins, own - (z.sum(1) - own) / 2


# --- compute ------------------------------------------------------------
X, y = make_data(N_TRAIN)
X_test, y_test = make_data(3000)
y = np.where(rng.random(N_TRAIN) < LABEL_NOISE, rng.integers(0, CLASSES, N_TRAIN), y)
networks = {"hard labels": train(X, y, 0, 0), "softer targets": train(X, y, EPSILON, ALPHA)}
results = {name: measure(w) for name, w in networks.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 7.5), layout="constrained")
gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 150), np.linspace(-1.35, 1.45, 140))
colors = np.array([plt.matplotlib.colors.to_rgb(f"C{c}") for c in range(CLASSES)])
for a, (name, w) in zip(ax[0], networks.items()):
    p = softmax(forward(w, np.c_[gx.ravel(), gy.ravel()])[-1])
    sure = (p.max(1, keepdims=True) - 1 / 3) * 1.5         # 0 = no idea (white), 1 = certain (full colour)
    a.imshow((1 - 0.75 * sure * (1 - p @ colors)).clip(0, 1).reshape(*gx.shape, 3), origin="lower",
             extent=(-1.5, 1.5, -1.35, 1.45))
    a.scatter(*X.T, c=colors[y], s=22, edgecolor="white", lw=0.7)
    a.set(title=f"{name}: {results[name][0]['confidence']:.0%} sure, {results[name][0]['accuracy']:.0%} right",
          xticks=[], yticks=[])
    a.grid(False)

for (name, (_, bins, gaps)), color in zip(results.items(), ["0.5", "C6"]):
    ax[1, 0].hist(gaps.clip(-5, 20), np.arange(-5, 20.5, 0.5), color=color, alpha=0.65, label=name)
    ax[1, 1].plot(bins[:, 1], bins[:, 2], "o-", color=color, label=name)
if EPSILON > 0:
    best_gap = np.log(CLASSES * (1 - EPSILON) / EPSILON + 1)
    ax[1, 0].axvline(best_gap, color="k", ls="--", lw=1.3, label=f"best gap for ε = {EPSILON}: {best_gap:.1f}")
ax[1, 0].set(title="score gaps on the training points", xlabel="labelled class minus average of the others")
ax[1, 0].legend()
ax[1, 1].plot([0.3, 1], [0.3, 1], "--", color="0.6", label="perfectly honest")
ax[1, 1].set(title="new points", xlabel="stated confidence", ylabel="actual accuracy", ylim=(0, 1.02))
ax[1, 1].legend()

print(f"{'':<20}{'hard labels':>12}{'softer':>10}")
for key in results["hard labels"][0]:
    print(f"{key:<20}" + "".join(f"{r[0][key]:>{w}.3f}" for r, w in zip(results.values(), (12, 10))))
plt.show()
