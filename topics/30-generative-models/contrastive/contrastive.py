"""Contrastive learning with the CLIP loss (InfoNCE).

Two small encoders learn to place matching "image" and "text" vectors at the same spot of
a circle. The only supervision is which items belong together in the batch.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BATCH = 12            # pairs per batch; the other items in the batch are the negatives (2 to 32)
TEMPERATURE = 0.15    # 0.03 to 1; small = concentrate on the hardest negatives
PAIR_NOISE = 0.3      # how much the two views of a pair differ (0 to 1)
LEARNING_RATE = 0.01
STEPS = 2000
PAIRS = 64
SEED = 1

rng = np.random.default_rng(SEED)


class Encoder:
    """6 inputs → 32 tanh units → a unit vector in 2-D. Backpropagation and Adam by hand."""

    def __init__(self):
        self.params = [rng.normal(0, 6**-0.5, (6, 32)), np.zeros(32), rng.normal(0, 32**-0.5, (32, 2)), np.zeros(2)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def __call__(self, x):
        W1, b1, W2, b2 = self.params
        self.x, self.h = x, np.tanh(x @ W1 + b1)
        out = self.h @ W2 + b2
        self.length = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        self.u = out / self.length
        return self.u

    def learn(self, g, lr):
        """One Adam step, given g = dLoss/d(unit vector)."""
        g = (g - (g * self.u).sum(1, keepdims=True) * self.u) / self.length    # back through the normalization
        gh = g @ self.params[2].T * (1 - self.h**2)
        grads = [self.x.T @ gh, gh.sum(0), self.h.T @ g, g.sum(0)]
        self.t += 1
        for p, grad, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (grad - m)
            v += 0.001 * (grad**2 - v)
            p -= lr * m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def softmax(s, axis):
    e = np.exp(s - s.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def clip_loss(u, v):
    """Symmetric InfoNCE: every row and every column must pick its partner on the diagonal."""
    n = len(u)
    s = u @ v.T / TEMPERATURE
    rows, cols = softmax(s, 1), softmax(s, 0)
    loss = -np.mean(np.log(np.diag(rows)) + np.log(np.diag(cols))) / 2
    ds = (rows + cols - 2 * np.eye(n)) / (2 * n)                  # dLoss/dS: softmax minus target
    return loss, ds @ v / TEMPERATURE, ds.T @ u / TEMPERATURE


def retrieval_accuracy():
    """For how many of the images is the right text the most similar of all 64?"""
    return np.mean((image_encoder(images) @ text_encoder(texts).T).argmax(1) == np.arange(PAIRS))


# --- data: a hidden concept (an angle) seen through two different random "cameras" --------
concept = rng.uniform(0, 2 * np.pi, PAIRS)
features = np.c_[np.cos(concept), np.sin(concept), np.cos(2 * concept), np.sin(2 * concept)]
images, texts = [features @ rng.normal(size=(4, 6)) + rng.normal(0, PAIR_NOISE, (PAIRS, 6)) for _ in range(2)]

# --- train --------------------------------------------------------------
image_encoder, text_encoder = Encoder(), Encoder()
losses, accuracy = [], []
for step in range(STEPS):
    batch = rng.permutation(PAIRS)[:BATCH]
    loss, du, dv = clip_loss(image_encoder(images[batch]), text_encoder(texts[batch]))
    image_encoder.learn(du, LEARNING_RATE)
    text_encoder.learn(dv, LEARNING_RATE)
    losses.append(loss)
    if (step + 1) % 10 == 0:
        accuracy.append(retrieval_accuracy())
u, v = image_encoder(images), text_encoder(texts)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["circle", "matrix"], ["loss", "loss"], ["accuracy", "accuracy"]],
                             figsize=(9, 8.6), height_ratios=[3, 1, 1], layout="constrained")
a = ax["circle"]
a.plot(*np.stack([u, 1.1 * v]).transpose(2, 0, 1), color="0.6", lw=0.8)         # join the pairs
a.scatter(*u.T, s=42, c=concept, cmap="hsv", edgecolor="white", lw=0.5, label="image")
a.scatter(*(1.1 * v).T, s=36, c=concept, cmap="hsv", marker="D", edgecolor="white", lw=0.5, label="text (drawn a bit outside)")
a.set(title="embeddings, coloured by the hidden concept", aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25),
      xticks=[], yticks=[])
a.legend(loc="center")

shown = np.sort(rng.permutation(PAIRS)[:BATCH])
shown = shown[np.argsort(concept[shown])]                        # neighbours in the plot = similar concepts
image = ax["matrix"].imshow(u[shown] @ v[shown].T, cmap="RdBu_r", vmin=-1, vmax=1)
ax["matrix"].set(title="similarities in one batch (sorted by concept)", xlabel="text", ylabel="image", xticks=[], yticks=[])
ax["matrix"].grid(False)
fig.colorbar(image, ax=ax["matrix"], shrink=0.8)

smooth = np.array(losses)[:STEPS // 10 * 10].reshape(-1, 10).mean(1)
x = 10 * np.arange(1, len(smooth) + 1)
ax["loss"].plot(x, smooth, label="InfoNCE loss")
ax["loss"].axhline(np.log(BATCH), color="0.5", ls="--", lw=1, label=f"chance: log N = {np.log(BATCH):.2f}")
ax["loss"].set(ylabel="loss", ylim=(0, 1.35 * max(np.log(BATCH), smooth.max())))
ax["loss"].legend(loc="upper right", ncols=2)
ax["loss"].sharex(ax["accuracy"])
ax["accuracy"].plot(x, accuracy, color="C2", label="right text ranked first among all 64")
ax["accuracy"].set(xlabel="training step", ylabel="retrieval accuracy", ylim=(0, 1))
ax["accuracy"].legend(loc="upper right")

order = np.sort(np.arctan2(*u.T[::-1]))
widest_gap = np.diff(np.r_[order, order[0] + 2 * np.pi]).max()
print(f"batch size {BATCH}, temperature {TEMPERATURE}, {STEPS} steps")
print(f"InfoNCE loss                 {np.mean(losses[-200:]):.3f}   (chance: {np.log(BATCH):.2f})")
print(f"retrieval accuracy (64-way)  {np.mean(accuracy[-20:]):.0%}   (chance: {1 / PAIRS:.1%})")
print(f"similarity of true pairs     {np.mean((u * v).sum(1)):.3f}")
print(f"widest empty arc             {np.degrees(widest_gap):.0f}° of the circle")
plt.show()
