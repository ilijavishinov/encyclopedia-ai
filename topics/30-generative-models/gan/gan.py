"""Generative adversarial network (GAN) on 2-D data.

A generator turns noise into fake points and a discriminator tries to tell them from
real ones. Both are small networks with hand-written backpropagation.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "ring8"        # ring8 (8 Gaussians), moons, blob, grid (3 x 3)
G_LEARNING_RATE = 0.002
D_LEARNING_RATE = 0.002
D_STEPS = 1              # discriminator steps per generator step (1 to 5)
STEPS = 2000             # generator steps
BATCH = 64
SEED = 0

rng = np.random.default_rng(SEED)
SNAPSHOTS = [200, 500, STEPS]


class Net:
    """Fully connected leaky-ReLU network (linear output) with backpropagation and Adam."""

    def __init__(self, *sizes):
        self.params = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            gain = 1 if i == len(sizes) - 2 else 2
            self.params += [rng.normal(0, np.sqrt(gain / a), (a, b)), np.zeros(b)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        self.layers = [x]
        for i in range(0, len(self.params), 2):
            z = self.layers[-1] @ self.params[i] + self.params[i + 1]
            self.layers.append(z if i == len(self.params) - 2 else np.where(z > 0, z, 0.1 * z))
        return self.layers[-1]

    def backward(self, g):
        """g = dLoss/dOutput per example. Stores the gradients, returns dLoss/dInput."""
        self.grads = []
        for i in reversed(range(len(self.params) // 2)):
            self.grads = [self.layers[i].T @ g / len(g), g.mean(0)] + self.grads
            g = g @ self.params[2 * i].T
            if i > 0:
                g = g * np.where(self.layers[i] > 0, 1, 0.1)
        return g

    def step(self, lr):      # Adam with momentum 0.5, the usual choice for GANs
        self.t += 1
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            m += 0.5 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= lr * m / (1 - 0.5**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


CENTERS = 0.8 * np.array([[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])


def real(n):
    if DATASET == "ring8":
        return CENTERS[rng.integers(0, 8, n)] + rng.normal(0, 0.05, (n, 2))
    if DATASET == "grid":
        return 0.7 * rng.integers(-1, 2, (n, 2)) + rng.normal(0, 0.05, (n, 2))
    if DATASET == "blob":
        return [0.4, 0.3] + rng.normal(0, 0.15, (n, 2))
    t, lower = np.pi * rng.random(n), rng.random(n) < 0.5        # two interleaving half circles
    x = np.where(lower, 1 - np.cos(t), np.cos(t)) - 0.5
    y = np.where(lower, 0.5 - np.sin(t), np.sin(t)) - 0.25
    return (np.c_[x, y] * 0.85 + rng.normal(0, 0.05, (n, 2))) * [0.75, 0.9]


def fake(n):
    return G.forward(rng.normal(size=(n, 2)))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


# --- train --------------------------------------------------------------
G, D = Net(2, 64, 64, 2), Net(2, 64, 64, 1)
g = np.linspace(-1.4, 1.4, 80)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
history, pictures = [], []
for step in range(1, STEPS + 1):
    for _ in range(D_STEPS):                     # D: cross-entropy with labels real = 1, fake = 0
        x = np.r_[real(BATCH), fake(BATCH)]
        label = np.r_[np.ones(BATCH), np.zeros(BATCH)][:, None]
        D.backward(sigmoid(D.forward(x)) - label)
        D.step(D_LEARNING_RATE)

    d_fake = sigmoid(D.forward(fake(BATCH)))     # G: minimize -log D(G(z)), the non-saturating loss
    G.backward(D.backward(d_fake - 1))           # the gradient reaches G only through D
    G.step(G_LEARNING_RATE)
    history.append((sigmoid(D.forward(real(BATCH))).mean(), d_fake.mean()))

    if step in SNAPSHOTS:
        points = fake(300)
        D.forward(points[:40])
        uphill = D.backward(np.ones((40, 1)))    # direction in which D finds the fakes more real
        pictures.append((step, sigmoid(D.forward(grid)).reshape(80, 80), points, uphill))

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(12, 6.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[2.2, 1])
shown = real(300)
for a, (step, d_map, points, uphill) in zip(top.subplots(1, len(pictures), sharey=True), pictures):
    image = a.imshow(d_map, origin="lower", extent=(-1.4, 1.4, -1.4, 1.4), cmap="RdBu_r", vmin=0, vmax=1, alpha=0.6)
    a.scatter(*shown.T, s=5, color="k", alpha=0.5, label="real")
    a.scatter(*points.T, s=14, color="C1", edgecolor="white", lw=0.4, label="generated G(z)")
    length = np.linalg.norm(uphill, axis=1, keepdims=True) + 1e-9
    arrow = uphill / length * np.minimum(0.18, 0.04 * length)
    a.quiver(*points[:40].T, *arrow.T, angles="xy", scale_units="xy", scale=1, width=0.005)
    a.set(title=f"step {step}", xlim=(-1.4, 1.4), ylim=(-1.4, 1.4))
    a.grid(False)
top.axes[0].legend(loc="upper left", frameon=True, framealpha=0.8)
top.colorbar(image, ax=top.axes, label="D(x): probability of real", shrink=0.8)

width = max(1, STEPS // 100)                     # average over short blocks of steps
blocks = np.array(history)[:STEPS // width * width].reshape(-1, width, 2).mean(1)
a = bottom.subplots()
a.plot((np.arange(len(blocks)) + 1) * width, blocks, label=["mean D(real)", "mean D(fake)"])
a.axhline(0.5, color="0.5", ls=":", label="equilibrium")
a.set(xlabel="generator step", ylabel="mean of D", ylim=(0, 1))
a.legend(loc="upper right", ncols=3)

print(f"{DATASET}, {D_STEPS} D step(s) per G step, learning rates G {G_LEARNING_RATE}, D {D_LEARNING_RATE}")
if DATASET == "ring8":
    print(f"{'step':>6}{'modes hit':>12}{'modes with 5%+':>16}{'off-mode fakes':>16}")
    for step, _, points, _ in pictures:
        close = np.linalg.norm(points[:, None] - CENTERS[None], axis=2) < 0.15
        hits = close.sum(0)
        print(f"{step:>6}{(hits > 0).sum():>8} / 8{(hits >= 15).sum():>12} / 8{np.mean(~close.any(1)):>16.0%}")
print("D(real), D(fake) at the end: {:.2f}, {:.2f}".format(*np.mean(history[-50:], axis=0)))
plt.show()
