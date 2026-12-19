"""Data augmentation.

Trains the same small network on a few images of the letters b, d, p, q, once as they are
and once with fresh random edits in every batch, and compares them on new images.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PER_LETTER = 6        # real training images per letter
GEOMETRY = True       # random shifts and small rotations
STRENGTH = 1.5
MIRROR = False        # left-right flips: turns a b into a d, but keeps the label b
MIXING = "none"       # none, mixup, cutmix
STEPS = 600
BATCH, HIDDEN, N_TEST = 32, 32, 600
SEED = 2

S = 14                # images are S x S pixels
LETTERS = "bdpq"
row, col = np.mgrid[0:S, 0:S]
centre = (S - 1) / 2


def draw_letters(rng, y):
    """A stem and a bowl at a random position and angle, plus pixel noise."""
    n = len(y)
    u = [a[:, None, None] for a in rng.random((4, n))]
    angle, radius = rng.normal(0, 0.16, (n, 1, 1)), 2.1 + 0.2 * rng.normal(size=(n, 1, 1))
    right = np.where(y % 2 == 0, 1, -1)[:, None, None]      # b, p have the bowl on the right
    up = np.where(y < 2, 1, -1)[:, None, None]              # b, d have the stem going up
    X = col - centre - (4.4 * u[0] - 2.2)
    Y = centre - row - (3.6 * u[1] - 1.8)
    x = (np.cos(angle) * X + np.sin(angle) * Y) * right
    v = (-np.sin(angle) * X + np.cos(angle) * Y) * up
    stem = np.hypot(x + 1.9, np.maximum(0, abs(v - 0.6) - 3.8))
    bowl = abs(np.hypot(x - 0.2, v + 1.2) - radius)
    ink = np.clip(1.2 - np.minimum(stem, bowl) / (0.75 + 0.35 * u[2]), 0, 1)
    return ink + 0.12 * rng.normal(size=ink.shape)


def shift_and_rotate(images, dx, dy, angle):
    """Where did each output pixel come from? Read the input there, blending four neighbours."""
    padded = np.pad(images, ((0, 0), (1, 2), (1, 2)))
    u, v = col - centre - dx, row - centre - dy
    x = np.clip(np.cos(angle) * u + np.sin(angle) * v + centre, -1, S) + 1
    y = np.clip(-np.sin(angle) * u + np.cos(angle) * v + centre, -1, S) + 1
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy, i = x - x0, y - y0, np.arange(len(images))[:, None, None]
    return ((1 - fy) * ((1 - fx) * padded[i, y0, x0] + fx * padded[i, y0, x0 + 1])
            + fy * ((1 - fx) * padded[i, y0 + 1, x0] + fx * padded[i, y0 + 1, x0 + 1]))


def augment(rng, images, labels):
    """One fresh random edit per image. labels are one-hot rows."""
    n = len(images)
    if MIRROR:
        flip = rng.random(n) < 0.5
        images = np.where(flip[:, None, None], images[:, :, ::-1], images)
    if GEOMETRY:
        dx, dy = STRENGTH * rng.uniform(-1.5, 1.5, (2, n, 1, 1))
        images = shift_and_rotate(images, dx, dy, rng.normal(0, 0.12 * STRENGTH, (n, 1, 1)))
    if MIXING == "none":
        return images, labels
    partner = rng.permutation(n)
    if MIXING == "mixup":                                   # blend everything
        keep = rng.beta(0.4, 0.4, (n, 1, 1)) * np.ones((1, S, S))
    else:                                                   # cutmix: replace a square
        side = np.sqrt(1 - rng.random((n, 1, 1))) * S
        top, left = rng.random((2, n, 1, 1)) * S - side / 2
        keep = 1.0 - ((row >= top) & (row < top + side) & (col >= left) & (col < left + side))
    share = keep.mean((1, 2))[:, None]
    return keep * images + (1 - keep) * images[partner], share * labels + (1 - share) * labels[partner]


class Network:
    """One hidden ReLU layer and a softmax, trained with Adam."""

    def __init__(self, rng):
        self.p = [rng.normal(0, 0.07, (S * S, HIDDEN)), np.zeros(HIDDEN), rng.normal(0, 0.2, (HIDDEN, 4)), np.zeros(4)]
        self.m, self.v, self.t = [0.0] * 4, [0.0] * 4, 0

    def forward(self, images):
        x = images.reshape(len(images), -1)
        h = np.maximum(0, x @ self.p[0] + self.p[1])
        z = h @ self.p[2] + self.p[3]
        e = np.exp(z - z.max(1, keepdims=True))
        return x, h, e / e.sum(1, keepdims=True)

    def train(self, images, labels):
        x, h, prob = self.forward(images)
        d_out = (prob - labels) / len(x)                    # gradient of the cross-entropy
        d_hid = (d_out @ self.p[2].T) * (h > 0)
        self.t += 1
        for i, g in enumerate([x.T @ d_hid, d_hid.sum(0), h.T @ d_out, d_out.sum(0)]):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g**2
            step = self.m[i] / (1 - 0.9**self.t) / (np.sqrt(self.v[i] / (1 - 0.999**self.t)) + 1e-8)
            self.p[i] = self.p[i] - 0.004 * step

    def accuracy(self, images, y):
        return np.mean(self.forward(images)[2].argmax(1) == y)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
y, y_test = np.arange(4 * PER_LETTER) % 4, np.arange(N_TEST) % 4
X, X_test = draw_letters(rng, y), draw_letters(rng, y_test)
plain, augmented = [Network(np.random.default_rng(SEED + 9)) for _ in range(2)]
history = []
for step in range(STEPS + 1):
    if step % 20 == 0:
        history.append([step, plain.accuracy(X_test, y_test), augmented.accuracy(X_test, y_test)])
    pick = rng.integers(len(X), size=BATCH)
    plain.train(X[pick], np.eye(4)[y[pick]])
    augmented.train(*augment(rng, X[pick], np.eye(4)[y[pick]]))
history = np.array(history)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(11, 4.6), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.35, 1])
axes = left.subplots(3, 8)
examples = [(X[i % len(X)], np.eye(4)[y[i % len(X)]]) for i in range(8)]
for _ in range(2):
    i = np.arange(8) % len(X)
    examples += list(zip(*augment(rng, X[i], np.eye(4)[y[i]])))
for a, (image, label) in zip(axes.flat, examples):
    a.imshow(image, cmap="Greys", vmin=-0.1, vmax=1)
    parts = [(v, c) for v, c in zip(label, LETTERS) if v > 0.005]
    a.set_title(" + ".join(c if len(parts) == 1 else f"{v:.0%} {c}" for v, c in parts), fontsize=9 if len(parts) == 1 else 6.5)
    a.set(xticks=[], yticks=[])
left.suptitle("top row: real training images, below: augmented copies", fontsize=11)
ax = right.subplots()
ax.plot(history[:, 0], history[:, 1], color="C1", lw=2.5, label="no augmentation")
ax.plot(history[:, 0], history[:, 2], color="C0", lw=2.5, label="with augmentation")
ax.set(title="accuracy on new images", xlabel="training step", ylim=(0.2, 1.02))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(loc="lower right")

print(f"{len(X)} real training images, {N_TEST} new images")
print(f"{'step':>6}{'plain':>9}{'augmented':>12}")
for s, a, b in history[np.linspace(0, len(history) - 1, 4).round().astype(int)]:
    print(f"{s:>6.0f}{a:>9.1%}{b:>12.1%}")
confusion = np.zeros((4, 4), int)
np.add.at(confusion, (y_test, augmented.forward(X_test)[2].argmax(1)), 1)
mirror_pairs = confusion[[0, 1, 2, 3], [1, 0, 3, 2]].sum()
print(f"mistakes of the augmented network: {N_TEST - np.trace(confusion)}, of which b/d or p/q mix-ups: {mirror_pairs}")
plt.show()
