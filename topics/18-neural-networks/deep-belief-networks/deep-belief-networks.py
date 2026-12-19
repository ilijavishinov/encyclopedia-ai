"""Deep belief networks: train one layer at a time, then recognise and dream.

Stacks two restricted Boltzmann machines on noisy 5 x 7 digits. The first learns
from pixels without labels, the second from the features of the first plus the label.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOISE = 0.05           # probability that a pixel is flipped (0 to 0.25)
HIDDEN_1 = 30          # features of layer 1 (4 to 60)
HIDDEN_2 = 60          # units of the top layer (10 to 100)
DREAM_STEPS = 50       # Gibbs steps in the top RBM before a dream is shown
EPOCHS_1, EPOCHS_2 = 40, 80
LEARNING_RATE = 0.05
SEED = 0

FONT = """01110100011001110101110011000101110 00100011000010000100001000010001110
01110100010000100010001000100011111 11111000100010000010000011000101110
00010001100101010010111110001000010 11111100001111000001000011000101110
00110010001000011110100011000101110 11111000010001000100010000100001000
01110100011000101110100011000101110 01110100011000101111000010001001100"""
DIGITS = np.array([[int(c) for c in digit] for digit in FONT.split()], float)   # 10 digits x 35 pixels
rng = np.random.default_rng(SEED)


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def sample(p):
    return (rng.random(p.shape) < p).astype(float)


def softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


def noisy_digits(n):
    label = np.arange(n) % 10
    return np.abs(DIGITS[label] - (rng.random((n, 35)) < NOISE)), label


class RBM:
    def __init__(self, n_visible, n_hidden, n_labels=0):
        self.W = rng.normal(0, 0.05, (n_visible, n_hidden))
        self.b, self.c = np.zeros(n_visible), np.zeros(n_hidden)
        self.n_labels = n_labels                  # the last visible units are a one-hot label

    def up(self, v):
        return sigmoid(self.c + v @ self.W)

    def down(self, h):
        a = self.b + h @ self.W.T
        if self.n_labels:
            k = self.n_labels
            return np.r_[sigmoid(a[:-k]), softmax(a[-k:])]
        return sigmoid(a)

    def train_epoch(self, data):
        """CD-1: contrastive divergence with one Gibbs step, one example at a time."""
        errors = []
        for v in data[rng.permutation(len(data))]:
            h = self.up(v)
            v_model = self.down(sample(h))
            h_model = self.up(v_model)
            self.W += LEARNING_RATE * (np.outer(v, h) - np.outer(v_model, h_model))
            self.b += LEARNING_RATE * (v - v_model)
            self.c += LEARNING_RATE * (h - h_model)
            errors.append(np.mean((v - v_model)[:len(v) - self.n_labels]**2))
        return np.mean(errors)

    def free_energy(self, v):
        return -v @ self.b - np.logaddexp(0, self.c + v @ self.W).sum(-1)


def classify(images):
    """Try every label on top of the features and take the one with the lowest free energy."""
    features = bottom.up(images)
    energies = [top.free_energy(np.c_[features, np.tile(label, (len(images), 1))]) for label in np.eye(10)]
    return np.argmin(energies, axis=0)


# --- greedy training ----------------------------------------------------
images, labels = noisy_digits(300)
test_images, test_labels = noisy_digits(200)
bottom = RBM(35, HIDDEN_1)
error_1 = [bottom.train_epoch(images) for _ in range(EPOCHS_1)]        # phase 1: pixels only, no labels

features = np.c_[bottom.up(images), np.eye(10)[labels]]                # phase 2: layer 1 is frozen
top = RBM(HIDDEN_1 + 10, HIDDEN_2, n_labels=10)
error_2, accuracy = [], []
for _ in range(EPOCHS_2):
    error_2.append(top.train_epoch(features))
    accuracy.append(np.mean(classify(test_images) == test_labels))

# dreams: keep the label fixed, let the top RBM settle, then pass the features down to pixels
h1 = sample(np.full((10, HIDDEN_1), 0.5))
for _ in range(DREAM_STEPS):
    h2 = sample(top.up(np.c_[h1, np.eye(10)]))
    h1 = sample(sigmoid(top.b + h2 @ top.W.T)[:, :HIDDEN_1])
dreams = bottom.down(h1)
closest = ((dreams[:, None] - DIGITS)**2).sum(-1).argmin(1)            # which clean digit does it look like?

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
upper, lower = fig.subfigures(2, 1, height_ratios=[1, 1.3])
axes = upper.subplots(2, 10)
for k in range(10):
    axes[0, k].imshow(images[k].reshape(7, 5), cmap="Greys", vmin=0, vmax=1)
    axes[1, k].imshow(dreams[k].reshape(7, 5), cmap="Greys", vmin=0, vmax=1)
    axes[1, k].set_xlabel(f"label {k}", color="k" if closest[k] == k else "C7")
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
axes[0, 0].set_ylabel("training data")
axes[1, 0].set_ylabel("dreams")
upper.suptitle(f"training digits; dreams after {DREAM_STEPS} Gibbs steps (red: wrong digit)", fontsize=11)

ax1, ax2 = lower.subplots(2, 1, sharex=True)
epochs_2 = np.arange(EPOCHS_1 + 1, EPOCHS_1 + EPOCHS_2 + 1)
ax1.plot(np.arange(1, EPOCHS_1 + 1), error_1, label="layer 1 (pixels)")
ax1.plot(epochs_2, error_2, label="top RBM (features)")
ax1.set(title="reconstruction error: layer 1 first, then the top layer on its features", ylim=(0, None))
ax1.legend()
ax2.plot(epochs_2, accuracy, color="C2")
ax2.set(title="test accuracy of the label with the lowest free energy", xlabel="epoch", ylim=(0, 1.02))
for ax in (ax1, ax2):
    ax.axvline(EPOCHS_1 + 0.5, color="0.5", ls=":")

print(f"network                  35 pixels - {HIDDEN_1} - {HIDDEN_2} (+ 10 label units), "
      f"{sum(a.size for rbm in (bottom, top) for a in (rbm.W, rbm.b, rbm.c))} parameters")
print(f"layer-1 recon. error     {error_1[0]:.3f} -> {error_1[-1]:.3f}")
print(f"top-layer recon. error   {error_2[0]:.3f} -> {error_2[-1]:.3f}")
print(f"test accuracy            {accuracy[-1]:.1%} (after the first epoch: {accuracy[0]:.1%})")
print(f"dreams with their digit  {(closest == np.arange(10)).sum()} of 10")
plt.show()
