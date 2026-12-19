"""Residual networks (ResNet): shortcuts keep the gradient alive in deep networks.

Trains two deep networks with the same data, width and optimiser on a spiral.
The only difference: the residual net computes h + F(h), the plain net just F(h).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit   # the logistic sigmoid 1 / (1 + exp(-z)) without overflow

# --- knobs (same as on the page) ---------------------------------------
DEPTH = 30             # hidden blocks (2 to 40)
ACTIVATION = "tanh"    # tanh, relu
STEPS = 700            # at least 50; the page stops at 3000
WIDTH = 12
LEARNING_RATE = 0.01
BATCH = 32
GRADIENT_STEP = 50     # training step at which the gradient of every block is recorded
SEED = 6

if ACTIVATION == "relu":
    act, act_slope = lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(float)
else:
    act, act_slope = np.tanh, lambda a: 1 - a**2      # slope written in terms of the output a


def spiral(n, rng):
    """Two interleaved spiral arms, one per class."""
    y, t = np.arange(n) % 2, rng.random(n)
    r, angle = 0.1 + 0.8 * t, 3.6 * t + np.pi * y
    return np.c_[r * np.cos(angle), r * np.sin(angle)] + rng.normal(0, 0.04, (n, 2)), y


class Network:
    def __init__(self, residual, rng):
        self.residual = residual
        spread = np.sqrt((2 if ACTIVATION == "relu" else 1) / WIDTH) * (0.5 if residual else 1)
        self.weights = [rng.normal(0, 1.5, (2, WIDTH))]
        self.weights += [rng.normal(0, spread, (WIDTH, WIDTH)) for _ in range(DEPTH)]
        self.weights += [rng.normal(0, 0.3, (WIDTH, 1))]
        self.biases = [rng.normal(0, 0.5, WIDTH), *np.zeros((DEPTH, WIDTH)), np.zeros(1)]
        self.params = self.weights + self.biases
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, X):
        """Returns the state h after every block, the output F of every block, and the final logit."""
        h = act(X @ self.weights[0] + self.biases[0])
        states, outputs = [h], []
        for W, b in zip(self.weights[1:-1], self.biases[1:-1]):
            F = act(h @ W + b)
            h = h + F if self.residual else F         # <- the whole idea of a ResNet
            outputs.append(F)
            states.append(h)
        return states, outputs, (h @ self.weights[-1] + self.biases[-1])[:, 0]

    def gradients(self, X, y):
        states, outputs, logit = self.forward(X)
        loss = np.mean(np.logaddexp(0, logit) - y * logit)
        delta = (expit(logit) - y)[:, None] / len(y)
        grads = [(states[-1].T @ delta, delta.sum(0))]
        dh = delta @ self.weights[-1].T               # d loss / d h after the last block
        for block in reversed(range(DEPTH)):
            delta = dh * act_slope(outputs[block])
            grads.append((states[block].T @ delta, delta.sum(0)))
            through_F = delta @ self.weights[block + 1].T
            dh = dh + through_F if self.residual else through_F   # the shortcut passes dh on unchanged
        delta = dh * act_slope(states[0])
        grads.append((X.T @ delta, delta.sum(0)))
        grads.reverse()
        return [g[0] for g in grads] + [g[1] for g in grads], loss

    def train_step(self, X, y):
        grads, loss = self.gradients(X, y)
        self.step += 1                                # Adam
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= LEARNING_RATE * (m / (1 - 0.9**self.step)) / (np.sqrt(v / (1 - 0.999**self.step)) + 1e-8)
        return loss, [np.linalg.norm(g) for g in grads[1:DEPTH + 1]]   # size of each block's gradient


# --- train both ---------------------------------------------------------
rng = np.random.default_rng(SEED)
X, y = spiral(240, rng)
nets = {name: Network(residual, np.random.default_rng(SEED))      # the same random numbers for both
        for name, residual in [("plain", False), ("residual", True)]}
losses, gradient_size = {}, {}
for name, net in nets.items():
    log = [net.train_step(X[i], y[i]) for i in rng.integers(len(X), size=(STEPS, BATCH))]
    losses[name] = [loss for loss, _ in log]
    gradient_size[name] = log[GRADIENT_STEP - 1][1]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plain", "residual"], ["loss", "loss"], ["grad", "grad"]], figsize=(9, 9.5),
                             height_ratios=[2, 1, 1], layout="constrained")
g = np.linspace(-1.2, 1.2, 150)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
accuracy = {}
for (name, net), color in zip(nets.items(), ["C3", "C2"]):
    accuracy[name] = np.mean((net.forward(X)[2] > 0) == y)
    p = expit(net.forward(grid)[2]).reshape(150, 150)
    ax[name].imshow(p, origin="lower", extent=(-1.2, 1.2) * 2, cmap="RdBu_r", vmin=0, vmax=1, alpha=0.5)
    for c in (0, 1):
        ax[name].scatter(*X[y == c].T, s=12, color=f"C{c}", edgecolor="white", lw=0.4)
    ax[name].set(title=f"{name} network: {accuracy[name]:.0%} correct", xticks=[], yticks=[])
    ax["loss"].plot(losses[name], color=color, lw=0.6, alpha=0.4)
    smooth = np.convolve(losses[name], np.ones(20) / 20, "valid")
    ax["loss"].plot(np.arange(len(smooth)) + 19, smooth, color=color, lw=2, label=name)
    shift = -0.2 if name == "plain" else 0.2
    ax["grad"].bar(np.arange(1, DEPTH + 1) + shift, gradient_size[name], 0.4, color=color)
ax["loss"].set(title="training loss (bold: average of 20 steps)", xlabel="training step", ylim=(0, None))
ax["loss"].legend()
ax["grad"].set(title=f"size of the weight gradient in each block at step {GRADIENT_STEP} (log scale)",
               xlabel="block (1 = closest to the input)", yscale="log")

print(f"parameters (each)   {sum(p.size for p in nets['plain'].params)}")
for name in nets:
    size = gradient_size[name]
    print(f"{name:<9} accuracy {accuracy[name]:.0%} after {STEPS} steps, "
          f"gradient at step {GRADIENT_STEP}: {size[0]:.1e} in block 1, {size[-1]:.1e} in block {DEPTH}")
plt.show()
