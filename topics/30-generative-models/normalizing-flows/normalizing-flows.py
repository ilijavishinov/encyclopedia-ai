"""Normalizing flow with affine coupling layers (RealNVP) on 2-D data.

Learns an invertible map between the data and a Gaussian by maximizing the exact
likelihood. One direction gives the density, the other generates new points.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "moons"     # moons, blobs, ring, spiral
LAYERS = 8            # coupling layers (2 to 12)
LEARNING_RATE = 0.006
STEPS = 3000
BATCH = 64
HIDDEN = 24           # units in each layer's scale-and-shift network
MAX_LOG_SCALE = 2     # keeps the stretch of one layer between e^-2 and e^2
SEED = 0

rng = np.random.default_rng(SEED)


def make_data(n=600):
    i, u, noise = np.arange(n), rng.random(n), rng.normal(size=(n, 2))
    if DATASET == "moons":
        c, s = np.cos(np.pi * u), np.sin(np.pi * u)
        x = np.c_[np.where(i % 2, 1 - c, c) - 0.5, np.where(i % 2, 0.5 - s, s) - 0.25]
        return (0.85 * x + 0.06 * noise) * [2, 2.4]
    if DATASET == "blobs":
        return 1.4 * np.c_[i % 2 * 2 - 1, i // 2 % 2 * 2 - 1] + 0.3 * noise
    if DATASET == "ring":
        r, a = 1.8 + 0.12 * noise[:, 0], 2 * np.pi * u
    else:             # two spiral arms
        r, a = 2.2 * (0.1 + 0.8 * u), 3.6 * u + np.pi * (i % 2)
    x = r[:, None] * np.c_[np.cos(a), np.sin(a)]
    return x + 0.066 * noise if DATASET == "spiral" else x


def make_layer():
    """A tiny network: one coordinate in → HIDDEN tanh units → (log-scale, shift) of the other one."""
    return [rng.normal(size=HIDDEN), rng.normal(size=HIDDEN), rng.normal(0, 0.01, (HIDDEN, 2)), np.zeros(2)]


def scale_and_shift(layer, a):
    W, b, V, c = layer
    h = np.tanh(a[:, None] * W + b)
    raw, shift = (h @ V + c).T
    return MAX_LOG_SCALE * np.tanh(raw / MAX_LOG_SCALE), shift, h


def to_gaussian(x, keep=None):
    """Data → Gaussian. Also returns log|det J|, which is just the sum of the log-scales."""
    z, logdet = x.copy(), np.zeros(len(x))
    for k, layer in enumerate(layers):
        a, b = k % 2, 1 - k % 2                  # coordinate a stays, coordinate b is moved
        s, shift, h = scale_and_shift(layer, z[:, a])
        if keep is not None:
            keep.append((z[:, a].copy(), z[:, b].copy(), s, h))
        z[:, b] = z[:, b] * np.exp(s) + shift
        logdet += s
    return z, logdet


def to_data(z):
    """Gaussian → data: undo the layers in reverse order. The small networks never need inverting."""
    x = z.copy()
    for k in reversed(range(LAYERS)):
        a, b = k % 2, 1 - k % 2
        s, shift, _ = scale_and_shift(layers[k], x[:, a])
        x[:, b] = (x[:, b] - shift) * np.exp(-s)
    return x


def neg_log_likelihood(x):
    """Change of variables: -log p(x) = -log N(z; 0, I) - log|det J|."""
    z, logdet = to_gaussian(x)
    return 0.5 * (z**2).sum(1) + np.log(2 * np.pi) - logdet


def gradients(x):
    """Backpropagation of the mean negative log-likelihood through all layers."""
    cache, grads = [], []
    g, _ = to_gaussian(x, cache)                 # d(z²/2)/dz = z
    for k in reversed(range(LAYERS)):
        a, b = k % 2, 1 - k % 2
        W, _, V, _ = layers[k]
        x_a, x_b, s, h = cache[k]
        g_scale = g[:, b] * x_b * np.exp(s) - 1  # the -1 comes from the log-determinant
        out = np.c_[g_scale * (1 - (s / MAX_LOG_SCALE) ** 2), g[:, b]]
        hidden = out @ V.T * (1 - h**2)
        grads.insert(0, [x_a @ hidden / len(x), hidden.mean(0), h.T @ out / len(x), out.mean(0)])
        g = g.copy()
        g[:, a] += hidden @ W
        g[:, b] *= np.exp(s)
    return grads


# --- train with Adam ----------------------------------------------------
X = make_data()
layers = [make_layer() for _ in range(LAYERS)]
params = [p for layer in layers for p in layer]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
history = [(0, neg_log_likelihood(X).mean())]
for step in range(1, STEPS + 1):
    grads = [g for layer in gradients(X[rng.integers(0, len(X), BATCH)]) for g in layer]
    for p, g, mi, vi in zip(params, grads, m, v):
        g = np.clip(g, -5, 5)
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= LEARNING_RATE * mi / (1 - 0.9**step) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    if step % 25 == 0:
        history.append((step, neg_log_likelihood(X).mean()))

# --- draw ---------------------------------------------------------------
g = np.linspace(-3, 3, 121)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
density = np.exp(-neg_log_likelihood(grid)).reshape(121, 121)
samples = to_data(rng.normal(size=(500, 2)))

fig, ax = plt.subplot_mosaic([["density", "samples"], ["nll", "nll"]], figsize=(9, 6.8),
                             height_ratios=[2.2, 1], layout="constrained")
ax["density"].imshow(np.sqrt(density), origin="lower", extent=(-3, 3, -3, 3))
ax["density"].scatter(*X[:300].T, s=4, color="k", alpha=0.5, label="data")
ax["density"].set_title("model density p(x)")
line = np.linspace(-2.5, 2.5, 400)
for c in np.arange(-2, 2.1, 0.5):                # straight lines of the Gaussian's space, warped
    for z in (np.c_[np.full(400, c), line], np.c_[line, np.full(400, c)]):
        ax["samples"].plot(*to_data(z).T, color="0.75", lw=0.8)
ax["samples"].plot([], [], color="0.75", label="warped Gaussian grid")
ax["samples"].scatter(*samples.T, s=7, color="C1", label="new samples", zorder=3)
ax["samples"].set_title("samples: Gaussian noise through the inverse flow")
for key in ("density", "samples"):
    ax[key].set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    ax[key].grid(False)
    ax[key].legend(loc="upper right")
ax["nll"].plot(*np.array(history).T)
ax["nll"].set(xlabel="training step", ylabel="−log p(x) in nats", title="average negative log-likelihood of the data")

print(f"{DATASET}: {LAYERS} coupling layers, {sum(p.size for p in params)} parameters, {STEPS} steps")
print(f"average NLL before training   {history[0][1]:.3f} nats")
print(f"average NLL after training    {np.mean([h[1] for h in history[-10:]]):.3f} nats (mean of the last 250 steps)")
print(f"density summed over the plot  {density.sum() * (g[1] - g[0]) ** 2:.3f}   (1 = all the probability is in view)")
print(f"error of x → z → x            {abs(to_data(to_gaussian(X)[0]) - X).max():.1e}")
plt.show()
