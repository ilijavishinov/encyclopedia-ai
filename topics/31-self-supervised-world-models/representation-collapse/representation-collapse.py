"""Representation collapse: why "give both views the same embedding" is not enough.

Trains the same small encoder with one of six objectives and looks at the
singular values of its embeddings: all tiny = complete collapse, only a few
large ones = dimensional collapse.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
# invariance, stop-gradient, simsiam (stop-gradient + predictor), variance (hinge only),
# vicreg (variance + covariance), infonce (contrastive)
OBJECTIVE = "invariance"
AUGMENTATION = 1.0     # strength, 0.5 to 3: how much each view disturbs the informative factors
BATCH = 48
STEPS = 1500
LEARNING_RATE = 0.005
TAU = 0.2              # temperature of InfoNCE
SEED = 2

D = 8                  # size of the embedding
rng = np.random.default_rng(SEED)
angles = 2 * np.pi * np.arange(4) / 4 + 0.4
rotation = np.linalg.qr(rng.normal(size=(8, 8)))[0]


def images(n):
    """Four informative factors: a 2-D shape that depends on the class and two style numbers."""
    c = rng.integers(0, 4, n)
    factors = np.c_[np.cos(angles[c]), np.sin(angles[c]), np.zeros((n, 2))]
    return factors + rng.normal(0, [0.3, 0.3, 0.8, 0.8], (n, 4)), c


def view(factors):
    """Disturb the factors, add four inputs of pure noise, mix all eight by a rotation."""
    noisy = factors + rng.normal(0, 0.15 * AUGMENTATION, factors.shape)
    return np.c_[noisy, rng.normal(size=factors.shape)] @ rotation.T


class Net:
    """8 inputs, one hidden layer, 8 linear outputs, trained with Adam."""

    def __init__(self, hidden, act, slope, gain, decay=0.0):
        self.w = [rng.normal(0, (gain / 8)**0.5, (8, hidden)), np.zeros(hidden),
                  rng.normal(0, hidden**-0.5, (hidden, D)), np.zeros(D)]
        self.m, self.v, self.t = [0 * w for w in self.w], [0 * w for w in self.w], 0
        self.act, self.slope, self.decay = act, slope, decay

    def __call__(self, X):
        self.X, self.H = X, self.act(X @ self.w[0] + self.w[1])
        return self.H @ self.w[2] + self.w[3]

    def step(self, dZ):
        """One Adam step from the gradient at the output; returns the gradient at the input."""
        dH = dZ @ self.w[2].T * self.slope(self.H)
        dX = dH @ self.w[0].T
        self.t += 1
        for w, g, m, v in zip(self.w, [self.X.T @ dH, dH.sum(0), self.H.T @ dZ, dZ.sum(0)], self.m, self.v):
            g = g + self.decay * w
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            w -= LEARNING_RATE * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
        return dX


def unit(Z):
    length = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / length, length


def through_unit(dU, U, length):
    """Gradient of z / |z|: only the part at right angles to z counts."""
    return (dU - (dU * U).sum(1, keepdims=True) * U) / length


def gradient(Z):
    """d loss / d Z. Rows i and i + BATCH are two views of the same image."""
    other = np.roll(Z, BATCH, axis=0)
    if OBJECTIVE == "simsiam":                     # the target is a constant: no gradient flows into `other`
        P, length = unit(predictor(Z))
        return predictor.step(through_unit(-0.5 * unit(other)[0], P, length) / len(Z))
    if OBJECTIVE == "infonce":                     # softmax over all other views must pick the partner
        U, length = unit(Z)
        scores = U @ U.T / TAU
        np.fill_diagonal(scores, -np.inf)
        p = np.exp(scores - scores.max(1, keepdims=True))
        error = p / p.sum(1, keepdims=True) - np.roll(np.eye(len(Z)), BATCH, axis=0)
        return through_unit((error @ U + error.T @ U) / (TAU * len(Z)), U, length)
    # squared distance between the views; a stop-gradient on each target in turn gives the same gradient
    dZ = 50 * (Z - other) / BATCH
    if OBJECTIVE in ("variance", "vicreg"):
        for rows in (slice(0, BATCH), slice(BATCH, None)):
            centred = Z[rows] - Z[rows].mean(0)
            cov = centred.T @ centred / (BATCH - 1)
            sd = np.sqrt(np.diag(cov) + 1e-4)
            dZ[rows] -= 25 * (sd < 1) * centred / (D * (BATCH - 1) * sd)      # hinge: keep every std above 1
            if OBJECTIVE == "vicreg":                                         # no two outputs alike
                dZ[rows] += 40 * centred @ (cov - np.diag(np.diag(cov))) / (D * (BATCH - 1))
    return dZ


def embedding():
    """What the loss sees: unit vectors for the cosine losses, the raw output otherwise."""
    Z = encoder(X_test)
    Z = unit(Z)[0] if OBJECTIVE in ("simsiam", "infonce") else Z
    return Z, Z - Z.mean(0)


# --- train --------------------------------------------------------------
decay = 1e-4 if OBJECTIVE == "simsiam" else 0.0
encoder = Net(32, np.tanh, lambda h: 1 - h**2, gain=1, decay=decay)
predictor = Net(16, lambda z: np.maximum(z, 0), lambda h: h > 0, gain=2, decay=decay)
factors, classes = images(400)
X_test = view(factors)
start = embedding()[1].std(0).mean()
spectra = []
for step in range(1, STEPS + 1):
    factors = images(BATCH)[0]
    Z = encoder(np.r_[view(factors), view(factors)])
    encoder.step(gradient(Z))
    if step % 10 == 0:
        spectra.append(np.linalg.svd(embedding()[1], compute_uv=False) / np.sqrt(len(X_test)))

Z, centred = embedding()
sigma, p = spectra[-1], spectra[-1] / spectra[-1].sum()
effective_rank = np.exp(-p @ np.log(p.clip(1e-12)))
means = np.array([Z[:200][classes[:200] == c].mean(0) for c in range(4)])
accuracy = np.mean(((Z[200:, None] - means)**2).sum(2).argmin(1) == classes[200:])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "spectrum"], ["time", "time"]], figsize=(9, 7), height_ratios=[1.6, 1],
                             layout="constrained")
projected = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
for c in range(4):
    ax["map"].scatter(*projected[classes == c].T, s=10, label=f"class {c + 1}")
reach = 1.1 * max(abs(projected).max(), 0.05)
ax["map"].set(title=f"embeddings, two main directions (scale ±{reach:.2g})",
              xlim=(-reach, reach), ylim=(-reach, reach))
ax["map"].legend(ncols=2)
index = np.arange(1, D + 1)
ax["spectrum"].bar(index, sigma.clip(1e-4), 0.7, label=f"after {STEPS} steps")
ax["spectrum"].plot(index, spectra[0], "k--", lw=1, label="after the first 10 steps")
ax["spectrum"].set(title=f"spectrum: effective rank {effective_rank:.2f} of {D}",
                   xlabel="singular value index", ylabel="std along this direction",
                   yscale="log", ylim=(1e-4, 10))
ax["spectrum"].legend(loc="upper right")
image = ax["time"].imshow(np.log10(np.transpose(spectra).clip(1e-4)), aspect="auto", vmin=-3, vmax=0.5,
                          extent=(0, STEPS, D + 0.5, 0.5), interpolation="nearest")
ax["time"].set(title="the spectrum during training", xlabel="training step",
               ylabel="singular value index", yticks=index)
ax["time"].grid(False)
fig.colorbar(image, ax=ax["time"], label="log10 of the std")

print(f"objective                {OBJECTIVE}, augmentation strength {AUGMENTATION}")
print(f"mean std per dimension   {centred.std(0).mean():.3f}   (before training {start:.3f})")
print(f"largest singular value   {sigma[0]:.3f}")
print(f"effective rank           {effective_rank:.2f} of {D}")
print(f"class probe              {accuracy:.1%}   (chance 25%)")
plt.show()
