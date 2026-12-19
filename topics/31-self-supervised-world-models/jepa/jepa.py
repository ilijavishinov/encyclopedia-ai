"""JEPA: predict the hidden part's embedding, not its pixels.

Two linear models see 5 patches of a toy image and predict the 6th. One predicts
pixels, the other predicts the code that it would give to the hidden patch.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXTURE = 2.0          # loudness (std) of the irrelevant texture, 0.2 to 2.5
SHARED = 0.4           # share of the texture that all patches have in common, 0 to 0.8 (= predictable)
CODE_SIZE = 2          # numbers in the code of both models, 1 to 5
STEPS = 3000
BATCH = 32
LEARNING_RATE = 0.01
SEED = 4

PIXELS, PATCHES = 10, 6
rng = np.random.default_rng(SEED)
content_look = rng.normal(size=(2, PIXELS))            # how content and texture show up in the pixels
texture_look = rng.normal(size=(3, PIXELS))
content_look /= np.linalg.norm(content_look, axis=1, keepdims=True)
texture_look /= np.linalg.norm(texture_look, axis=1, keepdims=True)


def images(n):
    """Patches (n, 6, 10): the same quiet content in every patch, plus a loud texture, plus noise."""
    c = rng.integers(0, 4, n)
    angle = 2 * np.pi * c / 4 + 0.4
    content = 0.6 * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.12, (n, 2))
    texture = rng.normal(0, TEXTURE, (n, 3))
    own = rng.normal(0, TEXTURE, (n, PATCHES, 3))      # the part that differs from patch to patch
    mixed = np.sqrt(SHARED) * texture[:, None] + np.sqrt(1 - SHARED) * own
    patches = (content @ content_look)[:, None] + mixed @ texture_look
    return patches + rng.normal(0, 0.1, patches.shape), c, texture


class Matrix:
    """A weight matrix trained with Adam."""

    def __init__(self, start):
        self.w, self.m, self.v, self.t = start, 0 * start, 0 * start, 0

    def step(self, g):
        self.t += 1
        self.m += 0.1 * (g - self.m)
        self.v += 0.001 * (g**2 - self.v)
        m, v = self.m / (1 - 0.9**self.t), self.v / (1 - 0.999**self.t)
        self.w = self.w - LEARNING_RATE * m / (np.sqrt(v) + 1e-8)


def whiten(E):
    """Rescale the encoder so that the codes of single patches are uncorrelated with variance 1.
    This is the toy's protection against collapse (real JEPAs use a slow teacher network)."""
    values, vectors = np.linalg.eigh(E.T @ patch_covariance @ E)
    return E @ (vectors / np.sqrt(values)) @ vectors.T


def class_probe(code, labels):
    """Linear discriminant analysis: fitted on the first half, accuracy on the second half."""
    half = len(code) // 2
    means = np.array([code[:half][labels[:half] == c].mean(0) for c in range(4)])
    inside = code[:half] - means[labels[:half]]
    inverse = np.linalg.inv(inside.T @ inside / half + 1e-9 * np.eye(code.shape[1]))
    d = code[half:, None] - means
    return np.mean(np.einsum("ncj,jk,nck->nc", d, inverse, d).argmin(1) == labels[half:])


def texture_r2(code, texture):
    """How much of the image's texture a linear regression can read off the code."""
    X = np.c_[code, np.ones(len(code))]
    rest = texture - X @ np.linalg.lstsq(X, texture, rcond=None)[0]
    return np.mean(1 - rest.var(0) / texture.var(0))


# --- train both models on the same images -------------------------------
patch_covariance = np.cov(images(600)[0].reshape(-1, PIXELS).T)
start = rng.normal(0, 0.3, (PIXELS, CODE_SIZE))
pixel_encoder, decoder = Matrix(start), Matrix(rng.normal(0, 0.3, (CODE_SIZE, PIXELS)))
jepa_encoder, predictor = Matrix(whiten(start)), Matrix(0.5 * np.eye(CODE_SIZE))
test, classes, texture = images(400)
history = []
for step in range(STEPS + 1):
    if step % 20 == 0:
        codes = {"JEPA": test.mean(1) @ jepa_encoder.w, "pixel prediction": test.mean(1) @ pixel_encoder.w}
        history.append([class_probe(code, classes) for code in codes.values()])
    patches = images(BATCH)[0]
    target, context = patches[:, 0], patches[:, 1:].mean(1)

    code = context @ pixel_encoder.w                              # pixel model: code -> pixels of the target
    error = 2 * (code @ decoder.w - target) / BATCH
    g_encoder, g_decoder = context.T @ error @ decoder.w.T, code.T @ error
    pixel_encoder.step(g_encoder)
    decoder.step(g_decoder)

    code = context @ jepa_encoder.w                               # JEPA: code -> code of the target
    error = 2 * (code @ predictor.w - target @ jepa_encoder.w) / BATCH
    g_encoder, g_predictor = context.T @ error @ predictor.w.T, code.T @ error    # none through the target
    jepa_encoder.step(g_encoder)
    predictor.step(g_predictor)
    jepa_encoder.w = whiten(jepa_encoder.w)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["pixel prediction", "JEPA"], ["probe", "probe"]], figsize=(9, 7),
                             height_ratios=[1.6, 1], layout="constrained")
for name, code in codes.items():
    flat = np.c_[code, np.zeros(len(code))][:, :2]
    for c in range(4):
        ax[name].scatter(*flat[classes == c].T, s=12, label=f"class {c + 1}")
    ax[name].set(title=f"codes learned by {name}", xlabel="first number of the code", ylabel="second number")
ax["JEPA"].legend(loc="center left", bbox_to_anchor=(1, 0.5))
for k, name in enumerate(codes):
    ax["probe"].plot(np.arange(0, STEPS + 1, 20), [h[k] for h in history], label=name)
ax["probe"].axhline(0.25, color="0.6", lw=1, ls="--", label="chance")
ax["probe"].set(title="can a linear probe read the class off the code?", xlabel="training step",
                ylabel="accuracy", ylim=(0, 1.03))
ax["probe"].yaxis.set_major_formatter("{x:.0%}")
ax["probe"].legend(loc="center left", bbox_to_anchor=(1, 0.5))

for k, (name, code) in enumerate(codes.items()):
    print(f"{name:<17} class probe {history[-1][k]:6.1%}   texture R2 {texture_r2(code, texture):.2f}")
plt.show()
