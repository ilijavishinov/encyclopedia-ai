"""Variational autoencoder (VAE) on 2-D data.

Trains a small encoder and decoder with hand-written backpropagation and the
reparameterization trick, then samples new data by decoding random Gaussian points.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "ring"      # ring, moons, blobs, spiral
BETA = 1.0            # weight of the KL term (0.01 to 100)
LEARNING_RATE = 0.005
STEPS = 3000
BATCH = 32
DECODER_NOISE = 0.08  # standard deviation of p(x|z): how exact a reconstruction must be
SEED = 4

rng = np.random.default_rng(SEED)


class Net:
    """Fully connected tanh network (linear output) with backpropagation and Adam."""

    def __init__(self, *sizes):
        self.params = []
        for a, b in zip(sizes, sizes[1:]):
            self.params += [rng.normal(0, a**-0.5, (a, b)), np.zeros(b)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        self.layers = [x]
        for i in range(0, len(self.params), 2):
            z = self.layers[-1] @ self.params[i] + self.params[i + 1]
            self.layers.append(z if i == len(self.params) - 2 else np.tanh(z))
        return self.layers[-1]

    def backward(self, g):
        """g = dLoss/dOutput per example. Stores the gradients, returns dLoss/dInput."""
        self.grads = []
        for i in reversed(range(len(self.params) // 2)):
            self.grads = [self.layers[i].T @ g / len(g), g.mean(0)] + self.grads
            g = g @ self.params[2 * i].T
            if i > 0:
                g = g * (1 - self.layers[i] ** 2)
        return g

    def step(self, lr):
        self.t += 1
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            g = np.clip(g, -5, 5)
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= lr * m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def make_data(n=300):
    half, u = np.arange(n) % 2, rng.random(n)
    if DATASET == "ring":
        x = 0.8 * np.c_[np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)] + rng.normal(0, 0.05, (n, 2))
    elif DATASET == "moons":
        c, s = np.cos(np.pi * u), np.sin(np.pi * u)
        x = np.c_[np.where(half, 1 - c, c) - 0.5, np.where(half, 0.5 - s, s) - 0.25] * 0.85
        x = (x + rng.normal(0, 0.06, (n, 2))) * [0.75, 0.9]
    elif DATASET == "blobs":
        a = np.pi / 2 * (np.arange(n) % 4) + 0.5
        x = 0.62 * np.c_[np.cos(a), np.sin(a)] + rng.normal(0, 0.12, (n, 2))
    else:  # two spiral arms
        a = 3.6 * u + np.pi * half
        x = (0.1 + 0.8 * u)[:, None] * np.c_[np.cos(a), np.sin(a)] + rng.normal(0, 0.02, (n, 2))
    return x


# --- train --------------------------------------------------------------
X = make_data()
encoder, decoder = Net(2, 48, 48, 4), Net(2, 48, 48, 2)
history = []
for _ in range(STEPS):
    x = X[rng.integers(0, len(X), BATCH)]
    out = encoder.forward(x)
    mu, logvar = out[:, :2], np.clip(out[:, 2:], -8, 4)
    sigma, eps = np.exp(logvar / 2), rng.normal(size=(BATCH, 2))
    z = mu + sigma * eps                                     # reparameterization trick
    error = decoder.forward(z) - x

    reconstruction = np.sum(error**2) / (2 * DECODER_NOISE**2) / BATCH
    kl = 0.5 * np.sum(mu**2 + sigma**2 - logvar - 1) / BATCH
    history.append((reconstruction, kl))

    dz = decoder.backward(error / DECODER_NOISE**2)          # dLoss/dz from the decoder ...
    dmu = dz + BETA * mu                                     # ... flows on into mu and sigma
    dlogvar = dz * eps * sigma / 2 + BETA * (sigma**2 - 1) / 2
    encoder.backward(np.c_[dmu, dlogvar])
    encoder.step(LEARNING_RATE)
    decoder.step(LEARNING_RATE)
history = np.array(history)
codes = encoder.forward(X)[:, :2]
samples = decoder.forward(rng.normal(size=(400, 2)))         # generate: decode random Gaussian points

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["latent", "data"], ["loss", "loss"]], figsize=(9, 7.2),
                             height_ratios=[2, 1], layout="constrained")
angle = np.arctan2(*(X - X.mean(0)).T[::-1])                 # the same colour = the same data point
circle = np.linspace(0, 2 * np.pi, 100)
for r in (1, 2):
    ax["latent"].plot(r * np.cos(circle), r * np.sin(circle), "0.5", ls="--", lw=1,
                      label="prior N(0, I): 1σ and 2σ" if r == 1 else None)
ax["latent"].scatter(*codes.T, s=14, c=angle, cmap="twilight_shifted")
ax["latent"].set(title="latent space: encoder means μ(x)", aspect="equal", xlim=(-4, 4), ylim=(-4, 4))
ax["latent"].legend(loc="upper right")
ax["data"].scatter(*X.T, s=14, c=angle, cmap="twilight_shifted", label="data (coloured by angle)")
ax["data"].scatter(*samples.T, s=10, color="C1", alpha=0.8, label="new samples: decoder(z), z ~ N(0, I)")
ax["data"].set(title=f"data space, β = {BETA:g}", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.2, 1.6))
ax["data"].legend(loc="upper center")
width = max(1, STEPS // 100)                                 # average over short blocks of steps
blocks = history[:len(history) // width * width].reshape(-1, width, 2).mean(1)
ax["loss"].plot(np.arange(len(blocks)) * width, blocks, label=["reconstruction", "KL"])
ax["loss"].set(xlabel="training step", ylabel="nats per point", ylim=(0, 1.3 * blocks[len(blocks) // 20:].max()))
ax["loss"].legend(loc="upper right", ncols=2)

reconstruction, kl = history[-200:].mean(0)
to_data = np.linalg.norm(samples[:, None] - X[None], axis=2).min(1)
print(f"β = {BETA:g}, {STEPS} steps on '{DATASET}' (averages over the last 200 steps)")
print(f"reconstruction term        {reconstruction:.3f}")
print(f"KL term                    {kl:.3f}")
print(f"-ELBO (β-weighted)         {reconstruction + BETA * kl:.3f}")
print(f"new sample → nearest data  {to_data.mean():.3f} on average")
plt.show()
