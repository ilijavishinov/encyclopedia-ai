"""SimCLR and MoCo: learning from "these two views come from the same image".

A small network is pretrained without labels on toy images (class shape, hue,
position). Probes then measure which of the three the embedding has kept.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "simclr"      # simclr (negatives = rest of the batch), moco (negatives = queue of old keys)
BATCH = 32             # images per step, 4 to 48
CROP = 1.0             # random-crop strength, 0 to 1: how much the position is re-drawn in each view
COLOR_JITTER = 1.0     # colour-jitter strength, 0 to 1: how much the hue is re-drawn
TAU = 0.2              # temperature of the softmax
QUEUE = 512            # MoCo: number of stored keys
MOMENTUM = 0.99        # MoCo: how slowly the key encoder follows
STEPS = 1500
LEARNING_RATE = 0.01
SEED = 2

rng = np.random.default_rng(SEED)
angles = 2 * np.pi * np.arange(4) / 4 + 0.4


def images(n):
    """Shape (2 numbers, depends on the class), hue (2) and position (2)."""
    c = rng.integers(0, 4, n)
    shape = np.c_[np.cos(angles[c]), np.sin(angles[c])] + rng.normal(0, 0.3, (n, 2))
    return np.c_[shape, rng.normal(0, 1.2, (n, 4))], c


def augment(X):
    """Strength a keeps the fraction sqrt(1 - a^2) of a nuisance and mixes in fresh noise."""
    a = np.array([COLOR_JITTER, COLOR_JITTER, CROP, CROP])
    nuisance = np.sqrt(1 - a**2) * X[:, 2:] + 1.2 * a * rng.normal(size=(len(X), 4))
    return np.c_[X[:, :2] + rng.normal(0, 0.15, (len(X), 2)), nuisance]


class Encoder:
    """6 inputs, 32 tanh neurons, a 3-D output scaled to length 1. Trained with Adam."""

    def __init__(self):
        self.w = [rng.normal(0, 6**-0.5, (6, 32)), np.zeros(32),
                  rng.normal(0, 32**-0.5, (32, 3)), np.zeros(3)]
        self.m, self.v, self.t = [0 * w for w in self.w], [0 * w for w in self.w], 0

    def __call__(self, X):
        self.X, self.H = X, np.tanh(X @ self.w[0] + self.w[1])
        Z = self.H @ self.w[2] + self.w[3]
        self.length = np.linalg.norm(Z, axis=1, keepdims=True)
        self.U = Z / self.length
        return self.U

    def step(self, dU):
        """One training step from the gradient of the loss with respect to the unit vectors."""
        dZ = (dU - (dU * self.U).sum(1, keepdims=True) * self.U) / self.length
        dH = dZ @ self.w[2].T * (1 - self.H**2)
        self.t += 1
        for w, g, m, v in zip(self.w, [self.X.T @ dH, dH.sum(0), self.H.T @ dZ, dZ.sum(0)], self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            w -= LEARNING_RATE * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def softmax(scores):
    e = np.exp(scores - scores.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def simclr_step(X):
    U = encoder(np.r_[augment(X), augment(X)])          # rows i and i + n are two views of one image
    n = len(U)
    scores = U @ U.T / TAU
    np.fill_diagonal(scores, -np.inf)                   # a view is not compared with itself
    p = softmax(scores)
    partner = np.eye(n)[(np.arange(n) + n // 2) % n]
    error = (p - partner) / (TAU * n)
    encoder.step(error @ U + error.T @ U)               # each view is both a query and a candidate
    return -np.log(p[partner == 1]).mean()


def moco_step(X):
    global queue
    keys, U = key_encoder(augment(X)), encoder(augment(X))
    p = softmax(np.c_[(U * keys).sum(1), U @ queue.T] / TAU)      # column 0: the own key
    encoder.step(((p[:, :1] - 1) * keys + p[:, 1:] @ queue) / (TAU * len(X)))
    for slow, fast in zip(key_encoder.w, encoder.w):              # the key encoder trails behind
        slow += (1 - MOMENTUM) * (fast - slow)
    queue = np.r_[queue, keys][-QUEUE:]                           # newest keys in, oldest out
    return -np.log(p[:, 0]).mean()


def probe(E, labels):
    """Nearest class mean: means from the first half of the images, accuracy on the second half."""
    half = len(E) // 2
    means = np.array([E[:half][labels[:half] == c].mean(0) for c in range(4)])
    nearest = ((E[half:, None] - means)**2).sum(2).argmin(1)
    return np.mean(nearest == labels[half:])


# --- pretrain without labels, probe along the way -----------------------
encoder, key_encoder = Encoder(), Encoder()
key_encoder.w = [w.copy() for w in encoder.w]
queue = rng.normal(size=(QUEUE, 3))
queue /= np.linalg.norm(queue, axis=1, keepdims=True)
X_test, classes = images(400)
hue, position = [2 * (X_test[:, i] > 0) + (X_test[:, i + 1] > 0) for i in (2, 4)]    # sign quadrants
factors = {"class": classes, "hue": hue, "position": position}
losses, history = [], []
for step in range(STEPS + 1):
    if step > 0:
        losses.append((simclr_step if METHOD == "simclr" else moco_step)(images(BATCH)[0]))
    if step % 10 == 0:
        E = encoder(X_test)
        history.append([probe(E, labels) for labels in factors.values()])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["class", "hue"], ["probe", "probe"], ["loss", "loss"]], figsize=(9, 9),
                             height_ratios=[2.2, 1, 0.7], layout="constrained")
for key, colors, title in [("class", "C0 C1 C2 C3".split(), "coloured by class (wanted)"),
                           ("hue", "C4 C5 C6 C7".split(), "coloured by hue quadrant (nuisance)")]:
    ax[key].add_patch(plt.Circle((0, 0), 1, fill=False, color="0.7"))
    for c, color in enumerate(colors):
        dots, front = factors[key] == c, E[:, 2] >= 0
        ax[key].scatter(*E[dots & front, :2].T, s=14, color=color, label=f"{key} {c + 1}")
        ax[key].scatter(*E[dots & ~front, :2].T, s=14, facecolor="none", edgecolor=color)
    ax[key].set(title=title, aspect="equal", xlim=(-1.1, 1.1), ylim=(-1.3, 1.1))
    ax[key].axis("off")
    ax[key].legend(loc="lower center", ncols=4, handletextpad=0, columnspacing=1)
for values, name, style in zip(np.transpose(history), factors, ["C0-", "C7--", "C3:"]):
    ax["probe"].plot(np.arange(0, STEPS + 1, 10), values, style, label=f"{name} probe")
ax["probe"].axhline(0.25, color="0.6", lw=1, ls="--", label="chance")
ax["probe"].set(title=f"{METHOD}: what can be read off the embedding", ylim=(0, 1))
ax["probe"].yaxis.set_major_formatter("{x:.0%}")
ax["probe"].legend(loc="center left", bbox_to_anchor=(1, 0.5))
ax["loss"].plot(losses, lw=0.8)
ax["loss"].set(title="contrastive loss", xlabel="pretraining step")

print(f"method               {METHOD}, batch of {BATCH} images")
print(f"negatives per view   {2 * BATCH - 2 if METHOD == 'simclr' else QUEUE}")
print(f"contrastive loss     {np.mean(losses[-10:]):.3f}")
for name, accuracy in zip(factors, history[-1]):
    print(f"{name + ' probe':<21}{accuracy:.1%}   (before training {history[0][[*factors].index(name)]:.1%})")
plt.show()
