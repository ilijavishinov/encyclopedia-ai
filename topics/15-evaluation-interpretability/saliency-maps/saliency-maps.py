"""Saliency maps, Grad-CAM and integrated gradients.

Trains a small convolutional network to say whether an image contains a plus and whether it
contains a ring, then asks with four methods which pixels an answer depends on.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXPLAIN = "plus"          # plus, ring: which of the two outputs to explain
PLUS, RING = (5, 13), (14, 5)   # column, row of the two shape centres; None leaves a shape out
BASELINE = 0.0            # grey value of the starting image for integrated gradients
NOISE = 0.15              # noise level for SmoothGrad
NETWORK = "trained"       # trained, random (sanity check: do the maps depend on the weights at all?)
SEED = 0
SIZE, STEPS, EPOCHS = 20, 40, 6

rng = np.random.default_rng(SEED)
row, col = np.mgrid[0:SIZE, 0:SIZE]


# --- images -------------------------------------------------------------
def plus(x, y):
    across, down = abs(col - x), abs(row - y)
    return ((across < 1) & (down <= 3) | (down < 1) & (across <= 3)).astype(float)


def ring(x, y):
    return np.clip(1.35 - abs(np.hypot(col - x, row - y) - 2.7), 0, 1)


def random_image(has_plus, has_ring):
    image = rng.normal(0, 0.12, (SIZE, SIZE))
    while True:
        a, b = rng.integers(4, SIZE - 4, (2, 2))
        if np.hypot(*(a - b)) > 8:
            break
    image += has_plus * plus(*a) * rng.uniform(0.7, 1) + has_ring * ring(*b) * rng.uniform(0.7, 1)
    if rng.random() < 0.5:                  # distractor: a bar, so "some line" is not enough for a plus
        x, y = rng.integers(0, SIZE - 5, 2)
        image[(y, slice(x, x + 6)) if rng.random() < 0.5 else (slice(y, y + 6), x)] += 0.7
    return image


def make_data(n):
    labels = rng.integers(0, 2, (n, 2))
    return np.array([random_image(*pair) for pair in labels]), labels


# --- network: conv 5x5 -> ReLU -> max pool 2 -> conv 3x3 -> ReLU -> average over the image -> 2 outputs
def patches(X, k):
    return np.lib.stride_tricks.sliding_window_view(X, (k, k), axis=(2, 3))     # n, channel, row, col, k, k


def new_network():
    return {"F1": rng.normal(0, np.sqrt(2 / 25), (6, 1, 5, 5)), "b1": np.zeros(6),
            "F2": rng.normal(0, np.sqrt(2 / 54), (10, 6, 3, 3)), "b2": np.zeros(10),
            "W": rng.normal(0, 0.3, (2, 10)), "c": np.zeros(2)}


def forward(P, X):
    A1 = np.maximum(np.einsum("nchwij,kcij->nkhw", patches(X[:, None], 5), P["F1"], optimize=True)
                    + P["b1"][:, None, None], 0)
    n, k, h, w = A1.shape
    pooled = A1.reshape(n, k, h // 2, 2, w // 2, 2).max((3, 5))
    A2 = np.maximum(np.einsum("nchwij,kcij->nkhw", patches(pooled, 3), P["F2"], optimize=True)
                    + P["b2"][:, None, None], 0)
    return A1, pooled, A2, A2.mean((2, 3)) @ P["W"].T + P["c"]


def spread_back(D, F):
    """Gradient with respect to the input of a convolution (the transposed convolution)."""
    n, _, h, w = D.shape
    k = F.shape[2]
    out = np.zeros((n, F.shape[1], h + k - 1, w + k - 1))
    for i in range(k):
        for j in range(k):
            out[:, :, i:i + h, j:j + w] += np.einsum("nkhw,kc->nchw", D, F[:, :, i, j], optimize=True)
    return out


def backward(P, X, d_out):
    """Chain rule from d(loss)/d(output) to the weights and to the pixels."""
    A1, pooled, A2, _ = forward(P, X)
    D2 = (d_out @ P["W"])[:, :, None, None] / A2[0, 0].size * (A2 > 0)
    grown = spread_back(D2, P["F2"]).repeat(2, 2).repeat(2, 3)
    D1 = grown * (A1 == pooled.repeat(2, 2).repeat(2, 3)) * (A1 > 0)     # only the winners of the max pool
    weights = {"W": d_out.T @ A2.mean((2, 3)), "c": d_out.sum(0), "b1": D1.sum((0, 2, 3)),
               "b2": D2.sum((0, 2, 3)),
               "F1": np.einsum("nchwij,nkhw->kcij", patches(X[:, None], 5), D1, optimize=True),
               "F2": np.einsum("nchwij,nkhw->kcij", patches(pooled, 3), D2, optimize=True)}
    return weights, lambda: spread_back(D1, P["F1"])[:, 0]


def train(P, X, Y, batch=32, lr=0.01):
    m, v = ({k: np.zeros_like(p) for k, p in P.items()} for _ in range(2))
    total, t = EPOCHS * (len(X) // batch), 0
    for _ in range(EPOCHS):
        for i in rng.permutation(len(X))[: len(X) // batch * batch].reshape(-1, batch):
            t += 1
            error = 1 / (1 + np.exp(-forward(P, X[i])[-1])) - Y[i]
            for k, g in backward(P, X[i], error / batch)[0].items():      # Adam
                m[k] += 0.1 * (g - m[k])
                v[k] += 0.01 * (g**2 - v[k])
                step = m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.99**t)) + 1e-8)
                P[k] -= lr * (1 - 0.9 * t / total) * step


# --- the four explanations ----------------------------------------------
def pixel_gradient(P, X, unit):
    d = np.zeros((len(X), 2))
    d[:, unit] = 1
    return backward(P, X, d)[1]()


def explain(P, image, unit):
    noisy = image + NOISE * rng.normal(size=(STEPS, SIZE, SIZE))
    path = BASELINE + (np.arange(STEPS) + 0.5)[:, None, None] / STEPS * (image - BASELINE)
    feature_maps = forward(P, image[None])[2][0]
    cam = np.maximum(np.tensordot(P["W"][unit], feature_maps, 1), 0) / feature_maps[0].size
    centres = 4.5 + 2 * np.arange(6)                     # pixel at the middle of each feature-map cell
    cam = np.array([np.interp(np.arange(SIZE), centres, line) for line in cam])
    cam = np.array([np.interp(np.arange(SIZE), centres, line) for line in cam.T]).T
    return {"gradient": abs(pixel_gradient(P, image[None], unit)[0]),
            "SmoothGrad": abs(pixel_gradient(P, noisy, unit).mean(0)),
            "Grad-CAM": cam,
            "integrated gradients": (image - BASELINE) * pixel_gradient(P, path, unit).mean(0)}


def deletion_curve(P, image, ranking, unit, steps=np.arange(0, 101, 4)):
    """Set the most important pixels to 0, a few at a time, and watch the output."""
    order = np.argsort(-ranking.ravel(), kind="stable")
    copies = np.repeat(image.reshape(1, -1), len(steps), 0)
    for copy, k in zip(copies, steps):
        copy[order[:k]] = 0
    return steps, forward(P, copies.reshape(-1, SIZE, SIZE))[-1][:, unit]


# --- compute ------------------------------------------------------------
P = new_network()
untrained = {k: p.copy() for k, p in P.items()}
train(P, *make_data(4000))
X_test, Y_test = make_data(500)
accuracy = ((forward(P, X_test)[-1] > 0) == Y_test).mean(0)
image = rng.normal(0, 0.05, (SIZE, SIZE))
image += (plus(*PLUS) if PLUS else 0) + (ring(*RING) if RING else 0)
net, unit = (P if NETWORK == "trained" else untrained), ["plus", "ring"].index(EXPLAIN)
maps = explain(net, image, unit)
score = forward(net, image[None])[-1][0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(10, 6.8), layout="constrained")
ax[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
ax[0, 0].set_title(f"image (explaining: {EXPLAIN})")
target = {"plus": PLUS and plus(*PLUS), "ring": RING and ring(*RING)}[EXPLAIN]
for a, (name, m) in zip(ax.flat[1:], maps.items()):
    top = np.quantile(abs(m), 0.995)
    a.imshow(m, cmap="RdBu_r", vmin=-top, vmax=top)
    a.set_title(name)
for a in ax.flat[:5]:
    a.grid(False)
    a.set(xticks=[], yticks=[])
for i, (name, m) in enumerate([*maps.items(), ("random order", rng.random((SIZE, SIZE)))]):
    ax[1, 2].plot(*deletion_curve(net, image, m, unit), color=["C0", "C2", "C1", "C6", "0.6"][i], label=name)
ax[1, 2].set(title="delete the most important pixels first", xlabel="pixels deleted",
             ylabel=f"output for {EXPLAIN}")
ax[1, 2].legend()

print(f"accuracy on new images   plus {accuracy[0]:.1%}, ring {accuracy[1]:.1%}")
print(f"outputs for this image   plus {score[0]:+.2f}, ring {score[1]:+.2f} (positive = present)")
start = forward(net, np.full((1, SIZE, SIZE), BASELINE))[-1][0, unit]
print(f"integrated gradients     sum {maps['integrated gradients'].sum():.2f}, output minus baseline output "
      f"{score[unit] - start:.2f}")
if target is not None:
    near = np.hypot(col - {"plus": PLUS, "ring": RING}[EXPLAIN][0],
                    row - {"plus": PLUS, "ring": RING}[EXPLAIN][1]) < 4.5
    for name, m in maps.items():
        heat = np.maximum(m, 0)
        print(f"{name:<24} {heat[near].sum() / heat.sum():.0%} of the heat is on the {EXPLAIN}")
plt.show()
