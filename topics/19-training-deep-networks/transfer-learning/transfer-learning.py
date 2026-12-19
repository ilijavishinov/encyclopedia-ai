"""Transfer learning and fine-tuning.

Pretrains a small network on a source task, copies its first k layers into a
network for a new task with few examples, and compares freezing, fine-tuning
and training from scratch.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ANGLE = 0              # degrees: how far the tiles of the target task are turned
EXAMPLES = 40          # labelled target examples
COPIED_LAYERS = 2      # 1, 2 or 3 hidden layers come from the source network (for the maps)
COPIED_STEP = 0.3      # step size of copied layers in fine-tuning, relative to new layers
REPEATS = 10           # number of target data sets to average over
SEED = 1

HIDDEN, STEPS, BATCH, LEARNING_RATE = 20, 300, 32, 0.01
rng = np.random.default_rng(SEED)


# --- the two tasks ------------------------------------------------------
def waves(X, angle):
    """Two wavy patterns that cross at right angles."""
    a = np.deg2rad(angle)
    u, v = np.cos(a) * X[..., 0] + np.sin(a) * X[..., 1], -np.sin(a) * X[..., 0] + np.cos(a) * X[..., 1]
    return np.sin(5 * u + 0.6) > 0, np.sin(5 * v - 0.4) > 0


def source_labels(X):
    p, q = waves(X, 0)
    return 2 * p + q                    # which of four tile types?


def target_labels(X):
    p, q = waves(X, ANGLE)
    return (p == q).astype(int)         # do the two patterns agree?


# --- many networks trained side by side (first array axis) --------------
def new_network(nets, classes):
    sizes, layers = [2, HIDDEN, HIDDEN, HIDDEN, classes], []
    for l in range(4):
        W = rng.normal(0, (1 if l else 2.5) / np.sqrt(sizes[l]), (nets, sizes[l] + 1, sizes[l + 1]))
        if l:
            W[:, -1] = 0                # last row: biases
        layers.append(W)
    return layers


def forward(layers, X):
    """Returns the activations of all layers; the last entry holds the class probabilities."""
    A = [X]
    for l, W in enumerate(layers):
        z = A[-1] @ W[:, :-1] + W[:, -1:]
        A.append(np.tanh(z) if l < 3 else z)
    p = np.exp(A[-1] - A[-1].max(-1, keepdims=True))
    A[-1] = p / p.sum(-1, keepdims=True)
    return A


def train(layers, X, labels, rates, steps=STEPS):
    """Adam on the cross-entropy; rates[l] scales the step size of layer l, 0 freezes it."""
    Y = np.eye(layers[-1].shape[-1])[labels]
    lowest = int(np.argmax(np.array(rates) > 0))           # nothing below this layer is trained
    m, v = [np.zeros_like(W) for W in layers], [np.zeros_like(W) for W in layers]
    for t in range(1, steps + 1):
        batch = rng.integers(X.shape[1], size=BATCH) if X.shape[1] > BATCH else slice(None)
        A = forward(layers, X[:, batch])
        d = (A[-1] - Y[:, batch]) / A[0].shape[1]
        for l in range(3, lowest - 1, -1):
            g = np.concatenate([A[l].swapaxes(1, 2) @ d, d.sum(1, keepdims=True)], axis=1)
            if l > lowest:
                d = d @ layers[l][:, :-1].swapaxes(1, 2) * (1 - A[l] ** 2)
            m[l] += 0.1 * (g - m[l])
            v[l] += 0.001 * (g**2 - v[l])
            step = m[l] / (1 - 0.9**t) / (np.sqrt(v[l] / (1 - 0.999**t)) + 1e-8)
            layers[l] = layers[l] - LEARNING_RATE * rates[l] * step
    return layers


def transfer(copied, rate):
    """Copy some layers of the source network, train on the target examples, test on new points."""
    layers = new_network(REPEATS, 2)
    for l in range(copied):
        layers[l] = np.repeat(source[l], REPEATS, axis=0)
    layers = train(layers, X, target_labels(X), [rate if l < copied else 1 for l in range(4)])
    accuracy = np.mean(forward(layers, X_test)[-1].argmax(-1) == target_labels(X_test), axis=1)
    return layers, accuracy


# --- compute ------------------------------------------------------------
X_source = rng.uniform(-1, 1, (1, 2000, 2))
source = train(new_network(1, 4), X_source, source_labels(X_source), [1, 1, 1, 1], steps=1500)
X_test = rng.uniform(-1, 1, (1, 1500, 2))
source_accuracy = np.mean(forward(source, X_test)[-1].argmax(-1) == source_labels(X_test))

X = rng.uniform(-1, 1, (REPEATS, EXAMPLES, 2))
scratch = transfer(0, 1)
frozen = [scratch] + [transfer(k, 0) for k in (1, 2, 3)]
tuned = [scratch] + [transfer(k, COPIED_STEP) for k in (1, 2, 3)]

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplot_mosaic([["source", "scratch", "frozen", "tuned"], ["curve"] * 4],
                               figsize=(10, 6.2), height_ratios=[1, 1.3], layout="constrained")
side = np.linspace(-1, 1, 120)
grid = np.stack(np.meshgrid(side, side), axis=-1).reshape(1, -1, 2)
area = {"extent": (-1, 1, -1, 1), "origin": "lower"}
k = COPIED_LAYERS
panels = {"source": (source, f"source task: {source_accuracy:.0%}"),
          "scratch": (scratch[0], f"from scratch: {scratch[1][0]:.0%}"),
          "frozen": (frozen[k][0], f"{k} layers frozen: {frozen[k][1][0]:.0%}"),
          "tuned": (tuned[k][0], f"{k} layers fine-tuned: {tuned[k][1][0]:.0%}")}
for name, (layers, title) in panels.items():
    ax, p = axes[name], forward([W[:1] for W in layers], grid)[-1][0]
    if name == "source":
        ax.imshow(p.argmax(-1).reshape(120, 120), **area, cmap="Pastel1", vmax=8)
    else:
        ax.imshow(p[:, 1].reshape(120, 120), **area, cmap="RdBu_r", alpha=0.7)
        ax.scatter(*X[0].T, c=target_labels(X[0]), cmap="RdBu_r", edgecolor="w", s=25)
    ax.set(title=title, xticks=[], yticks=[])

ax = axes["curve"]
for runs, color, label in [(frozen, "C6", "copied layers frozen"), (tuned, "C2", "copied layers fine-tuned")]:
    accuracy = np.array([a for _, a in runs])
    error = accuracy.std(1) / np.sqrt(REPEATS)
    ax.errorbar(range(4), accuracy.mean(1), error, fmt="o-", color=color, label=label)
ax.axhline(scratch[1].mean(), color="0.4", ls="--", label="from scratch")
ax.set(xlabel="hidden layers copied from the source network", ylabel="accuracy on the target task",
       xticks=range(4))
ax.yaxis.set_major_formatter("{x:.0%}")
ax.legend()

print(f"averages over {REPEATS} sets of {EXAMPLES} examples, tiles turned by {ANGLE} degrees")
print(f"from scratch         {scratch[1].mean():.1%}")
for k in (1, 2, 3):
    print(f"{k} copied: frozen {frozen[k][1].mean():.1%}, fine-tuned {tuned[k][1].mean():.1%}")
plt.show()
