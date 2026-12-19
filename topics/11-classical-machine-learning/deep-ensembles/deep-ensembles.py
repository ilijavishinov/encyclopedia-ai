"""Deep ensembles.

Trains the same small network ten times, then compares one network, the average of the predicted
probabilities and the average of the weights, and maps where the networks disagree.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
M = 5                 # networks in the ensemble (at most 10 are trained)
DIFFERENCE = "start"  # what differs: "start" (and data order), "order" (same start), "bootstrap" (and start)
N = 60                # training points
STEPS = 400
PROBE = (-0.1, 1.1)   # a place without data
SEED = 1

NETWORKS, HIDDEN, BATCH, LEARNING_RATE = 10, 20, 20, 0.01
rng = np.random.default_rng(SEED)
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))

# six islands of data with alternating classes and open sea in between
CENTRES = np.array([(-0.9, 0.5), (-0.2, -0.7), (0.8, 0.55), (-0.75, -0.35), (0.25, 0.4), (0.85, -0.45)])


def islands(n):
    k = np.arange(n) % 6
    return CENTRES[k] + rng.normal(0, 0.2, (n, 2)), (k >= 3).astype(float)


# All networks are trained side by side: every weight array has one leading axis "network".
def start_weights():
    """Layers 2 - H - H - 1. Large first weights give every network its own wiggly starting function."""
    count = 1 if DIFFERENCE == "order" else NETWORKS
    H = HIDDEN
    shapes = [(H, 2, 4), (H, 1, 4), (H, H, 1.2 / H**0.5), (H, 1, 0.3), (1, H, 1 / H**0.5), (1, 1, 0)]
    weights = [rng.normal(0, 1, (count, a, b)) * sd for a, b, sd in shapes]
    return [np.repeat(w, NETWORKS // count, axis=0) for w in weights]


def forward(weights, X):
    """X: (2, points) shared by all networks or (network, 2, points). Returns activations and logits."""
    W1, b1, W2, b2, W3, b3 = weights
    a = np.tanh(W1 @ X + b1)
    b = np.tanh(W2 @ a + b2)
    return a, b, W3 @ b + b3


def train(X, y):
    weights = start_weights()
    m, v = [np.zeros_like(w) for w in weights], [np.zeros_like(w) for w in weights]
    rows = np.tile(np.arange(N), (NETWORKS, 1))
    if DIFFERENCE == "bootstrap":
        rows = rng.integers(0, N, (NETWORKS, N))
    for step in range(1, STEPS + 1):
        batch = np.take_along_axis(rows, rng.integers(0, N, (NETWORKS, BATCH)), axis=1)
        x = X[batch].transpose(0, 2, 1)                              # (network, 2, batch)
        a, b, logit = forward(weights, x)
        d3 = (sigmoid(logit) - y[batch][:, None]) / BATCH            # backpropagation, layer by layer
        d2 = (weights[4].transpose(0, 2, 1) @ d3) * (1 - b**2)
        d1 = (weights[2].transpose(0, 2, 1) @ d2) * (1 - a**2)
        grads = [g for d, inputs in [(d1, x), (d2, a), (d3, b)]
                 for g in (d @ inputs.transpose(0, 2, 1), d.sum(axis=2, keepdims=True))]
        for w, g, mi, vi in zip(weights, grads, m, v):               # Adam
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            w -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    return weights


def predict(weights, X):
    """Probability of class 1: one row per network."""
    return sigmoid(forward(weights, np.asarray(X).T)[2][:, 0])


def log_loss(p, y):
    return -np.mean(np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1)))


def disagreement(p):
    """Entropy of the average minus average entropy: 0 if all networks say the same, at most ln 2."""
    entropy = lambda q: -(q * np.log(q + 1e-12) + (1 - q) * np.log(1 - q + 1e-12))
    return entropy(p.mean(axis=0)) - entropy(p).mean(axis=0)


# --- compute ------------------------------------------------------------
X, y = islands(N)
X_test, y_test = islands(1200)
weights = train(X, y)
p_test = predict(weights, X_test)
loss_probs, loss_weights = np.zeros(NETWORKS), np.zeros(NETWORKS)
for size in range(1, NETWORKS + 1):
    for _ in range(20):                                              # average over random choices of members
        chosen = rng.choice(NETWORKS, size, replace=False)
        loss_probs[size - 1] += log_loss(p_test[chosen].mean(axis=0), y_test) / 20
        averaged = [w[chosen].mean(axis=0, keepdims=True) for w in weights]
        loss_weights[size - 1] += log_loss(predict(averaged, X_test)[0], y_test) / 20

gx, gy = np.linspace(-1.6, 1.6, 121), np.linspace(-1.3, 1.3, 99)
grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
p_grid = predict(weights, grid)[:M]
far = np.min(np.linalg.norm(grid[:, None] - X, axis=2), axis=1) > 0.4
p_probe = predict(weights, [PROBE])[:M, 0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 7.5), height_ratios=[1.4, 1], layout="constrained")
extent = (-1.6, 1.6, -1.3, 1.3)
red_blue, purple = dict(cmap="RdBu_r", vmin=0, vmax=1, alpha=0.6), dict(cmap="Purples", vmin=0, vmax=0.6)
for a, values, look, title in [
        (ax[0, 0], p_grid.mean(axis=0), red_blue, "average probability"),
        (ax[0, 1], disagreement(p_grid), purple, "disagreement between the networks")]:
    a.imshow(values.reshape(99, 121), origin="lower", extent=extent, aspect="auto", **look)
    for p in p_grid:
        a.contour(gx, gy, p.reshape(99, 121), levels=[0.5], colors="0.4", linewidths=0.8)
    for c, color in [(0, "C0"), (1, "C1")]:
        a.scatter(*X[y == c].T, s=18, color=color, edgecolor="white", lw=0.5)
    a.plot(*PROBE, "kx", ms=10, mew=2.5)
    a.grid(False)
    a.set_title(title)
ax[1, 0].bar(range(1, M + 1), p_probe, color=np.where(p_probe > 0.5, "C1", "C0"))
ax[1, 0].axhline(p_probe.mean(), color="k", lw=2.5, label=f"average {p_probe.mean():.2f}")
ax[1, 0].set(title="what each network says at the cross", xlabel="network", ylabel="probability of class 1",
             ylim=(0, 1.15), xticks=range(1, M + 1))
ax[1, 0].legend(loc="upper right")
sizes = range(1, NETWORKS + 1)
ax[1, 1].plot(sizes, loss_probs, "C0o-", ms=4, label="average the probabilities")
ax[1, 1].plot(sizes, loss_weights, "C7", label="average the weights")
ax[1, 1].axhline(loss_probs[0], color="k", ls=":", label="one network")
ax[1, 1].set(title="log loss on test data", xlabel="number of networks", ylim=(0, None), xticks=sizes)
ax[1, 1].legend()

print(f"log loss        one network {loss_probs[0]:.3f}, ensemble of {M} {loss_probs[M - 1]:.3f},"
      f" ensemble of 10 {loss_probs[-1]:.3f}")
print(f"                average of the weights of {M} networks {loss_weights[M - 1]:.3f}")
accuracy = np.mean((p_test[:M].mean(axis=0) > 0.5) == y_test)
print(f"accuracy        one network {np.mean((p_test > 0.5) == y_test):.1%}, ensemble {accuracy:.1%}")
print(f"disagreement    test points {disagreement(p_test[:M]).mean():.2f}, "
      f"far from the data {disagreement(p_grid[:, far]).mean():.2f}")
print("at the cross    " + ", ".join(f"{p:.2f}" for p in p_probe) + f"; average {p_probe.mean():.2f}")
plt.show()
