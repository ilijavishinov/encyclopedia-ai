"""Multilayer perceptron & backpropagation.

Trains a small neural network on a 2-D toy dataset with hand-written
backpropagation and Adam, then shows what the network and each neuron learned.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "circle"   # circle, xor, gauss
HIDDEN = [4]         # neurons in each hidden layer, e.g. [] or [8, 8]
ACTIVATION = "tanh"  # tanh, relu, sigmoid, linear
LEARNING_RATE = 0.03
L2 = 0.0
EPOCHS = 300
BATCH = 20
SEED = 7

ACTIVATIONS = {      # name: (function, derivative written in terms of the output a)
    "tanh": (np.tanh, lambda a: 1 - a**2),
    "relu": (lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(float)),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda a: a * (1 - a)),
    "linear": (lambda z: z, np.ones_like),
}
act, act_slope = ACTIVATIONS[ACTIVATION]
rng = np.random.default_rng(SEED)


def make_data(n):
    if DATASET == "circle":   # class 0 is a ring around class 1
        y = rng.integers(0, 2, n)
        r, angle = np.where(y == 0, 0.8, 0.3), rng.uniform(0, 2 * np.pi, n)
        X = np.c_[r * np.cos(angle), r * np.sin(angle)] + rng.normal(0, 0.08, (n, 2))
    elif DATASET == "xor":    # opposite corners share a class
        X = rng.uniform(-1, 1, (n, 2))
        y = (X[:, 0] * X[:, 1] < 0).astype(int)
    else:                     # two Gaussian blobs
        y = rng.integers(0, 2, n)
        X = np.where(y[:, None] == 0, -0.4, 0.4) + rng.normal(0, 0.25, (n, 2))
    return X, y


def forward(X):
    """Activations of every layer. The last one is the raw score (logit)."""
    layers = [X]
    for i, (W, b) in enumerate(zip(weights, biases)):
        z = layers[-1] @ W + b
        layers.append(z if i == len(weights) - 1 else act(z))
    return layers


def backward(layers, y):
    """Gradients by the chain rule, from the last layer to the first."""
    p = 1 / (1 + np.exp(-layers[-1][:, 0]))
    delta = (p - y)[:, None] / len(y)        # d loss / d logit for cross-entropy
    grads = []
    for i in reversed(range(len(weights))):
        grads.append((layers[i].T @ delta + L2 * weights[i], delta.sum(0)))
        if i > 0:
            delta = (delta @ weights[i].T) * act_slope(layers[i])
    return grads[::-1]


def loss_and_accuracy(X, y):
    logit = forward(X)[-1][:, 0]
    loss = np.mean(np.logaddexp(0, logit) - y * logit)
    return loss, np.mean((logit > 0) == y)


# --- train with Adam ----------------------------------------------------
X, y = make_data(200)
X_test, y_test = make_data(200)
sizes = [2, *HIDDEN, 1]
weights = [rng.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in zip(sizes, sizes[1:])]
biases = [np.zeros(b) for b in sizes[1:]]
params = [p for pair in zip(weights, biases) for p in pair]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]

history, step = [], 0
for epoch in range(EPOCHS):
    order = rng.permutation(len(X))
    for batch in np.split(order, range(BATCH, len(X), BATCH)):
        grads = [g for pair in backward(forward(X[batch]), y[batch]) for g in pair]
        step += 1
        for p, g, mi, vi in zip(params, grads, m, v):
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    history.append((loss_and_accuracy(X, y)[0], loss_and_accuracy(X_test, y_test)[0]))

# --- draw ---------------------------------------------------------------
g = np.linspace(-1.2, 1.2, 120)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
maps = [a.reshape(120, 120, -1) for a in forward(grid)]
extent = (-1.2, 1.2, -1.2, 1.2)

fig = plt.figure(figsize=(9, 7.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[2, 1])
left, right = top.subplots(1, 2)
left.imshow(1 / (1 + np.exp(-maps[-1][..., 0])), origin="lower", extent=extent, cmap="RdBu_r", vmin=0, vmax=1, alpha=0.55)
for c, color in [(0, "C0"), (1, "C1")]:
    left.scatter(*X[y == c].T, s=16, color=color, edgecolor="white", lw=0.5, label=f"class {c}")
left.contour(g, g, maps[-1][..., 0], levels=[0], colors="k", linewidths=1.5)
left.grid(False)
left.set_title("prediction (line = decision boundary)")
left.legend(loc="upper right")
right.plot(np.array(history), label=["training", "test"])
right.set(title="loss", xlabel="epoch", ylabel="cross-entropy", ylim=(0, None))
right.legend()

if HIDDEN:
    neurons = [(i + 1, k) for i, width in enumerate(HIDDEN) for k in range(width)]
    axes = np.atleast_1d(bottom.subplots(1, len(neurons)))
    for a, (layer, k) in zip(axes, neurons):
        z = maps[layer][..., k]
        a.imshow(z, origin="lower", extent=extent, cmap="RdBu_r", vmin=-abs(z).max(), vmax=abs(z).max())
        a.set(title=f"layer {layer}, neuron {k + 1}", xticks=[], yticks=[])

print(f"network        {' - '.join(map(str, sizes))}, {sum(p.size for p in params)} parameters")
for name, data in [("training", (X, y)), ("test", (X_test, y_test))]:
    loss, accuracy = loss_and_accuracy(*data)
    print(f"{name:<14} loss {loss:.3f}, accuracy {accuracy:.1%}")
plt.show()
