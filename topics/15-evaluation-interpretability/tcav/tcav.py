"""Concept-based explanations (TCAV).

Trains a small network to recognise zebras in simulated photos, finds the direction of a concept
such as "stripes" in its hidden layer, and tests whether the zebra score depends on it.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
CONCEPT = "stripes"   # stripes, dots, grass, left, random: shown in the photos and the scatter plot
GRASS_BIAS = 0.5      # share of zebra training photos with grass (others: 1 - GRASS_BIAS), 0.5 to 0.95
EXAMPLES = 40         # example photos per concept
SEED = 1
SIZE, RUNS = 12, 12

rng = np.random.default_rng(SEED)
row, col = np.mgrid[0:SIZE, 0:SIZE]


# --- photos -------------------------------------------------------------
def photo(kind=None, grass=None, left=False):
    """A photo with the wanted properties. Everything that is not asked for is random."""
    kind = kind or rng.choice(["stripes", "dots", "plain"])
    grass = rng.random() < 0.5 if grass is None else grass
    x, y = (4 if left else rng.integers(4, 8)), rng.integers(4, 7)
    a, b = rng.integers(0, 4, 2)
    bars = (col + a) % 4 < 2
    texture = {"stripes": bars, "dots": bars & ((row + b) % 4 < 2), "plain": np.ones_like(bars)}[kind]
    light = rng.uniform(0.3, 0.7) if kind == "plain" else rng.uniform(0.7, 1)
    image = light * texture * ((col - x) ** 2 / 16 + (row - y) ** 2 / 10 <= 1)
    if grass:
        image[9:] = 0.6 + 0.2 * rng.normal(size=(3, SIZE))
    return (image + 0.1 * rng.normal(size=(SIZE, SIZE))).ravel()


def animals(n, zebra_grass, other_grass):
    """Every second photo shows a zebra (stripes)."""
    X = [photo("stripes", rng.random() < zebra_grass) if i % 2 else
         photo(rng.choice(["dots", "plain"]), rng.random() < other_grass) for i in range(n)]
    return np.array(X), np.arange(n) % 2


ASK = {"stripes": {"kind": "stripes"}, "dots": {"kind": "dots"}, "grass": {"grass": True},
       "left": {"left": True},
       "random": {}}


# --- network: 144 - 16 - 10 - 1 with ReLU, trained with Adam --------------
def forward(X):
    h1 = np.maximum(X @ W[0] + b[0], 0)
    h2 = np.maximum(h1 @ W[1] + b[1], 0)
    return h1, h2, (h2 @ W[2] + b[2])[:, 0]


X, y = animals(800, GRASS_BIAS, 1 - GRASS_BIAS)
sizes = [SIZE**2, 16, 10, 1]
W = [rng.normal(0, np.sqrt(2 / m), (m, n)) for m, n in zip(sizes, sizes[1:])]
b = [np.zeros(n) for n in sizes[1:]]
params = W + b
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
for t in range(1, 261):
    i = rng.integers(0, len(X), 16)
    h1, h2, logit = forward(X[i])
    d3 = ((1 / (1 + np.exp(-logit)) - y[i]) / 16)[:, None]
    d2 = d3 @ W[2].T * (h2 > 0)
    d1 = d2 @ W[1].T * (h1 > 0)
    grads = [X[i].T @ d1, h1.T @ d2, h2.T @ d3, d1.sum(0), d2.sum(0), d3.sum(0)]
    for p, g, mi, vi in zip(params, grads, m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= 0.01 * (1 - 0.8 * t / 260) * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)


# --- TCAV ---------------------------------------------------------------
def concept_vector(A, B):
    """Logistic regression between two clouds of activations: unit normal vector and accuracy."""
    H, label = np.r_[A, B], np.r_[np.ones(len(A)), np.zeros(len(B))]
    F = np.c_[(H - H.mean(0)) / np.sqrt(H.var(0).mean()), np.ones(len(H))]
    ridge, w = np.r_[np.full(H.shape[1], 0.8), 1e-6], np.zeros(F.shape[1])
    for _ in range(6):
        p = 1 / (1 + np.exp(-np.clip(F @ w, -30, 30)))
        w -= np.linalg.solve((F.T * (p * (1 - p))) @ F + np.diag(ridge), F.T @ (p - label) + ridge * w)
    return w[:-1] / np.linalg.norm(w[:-1]), np.mean((F @ w > 0) == label)


def welch_p_value(a, b):
    """Two-sided t-test for different means (written out because one group may have no spread at all)."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1) + 1e-12)
    return 2 * stats.t.sf(abs(a.mean() - b.mean()) / np.sqrt(va + vb + 1e-12), max(1, df))


def photos(concept):
    return np.array([photo(**ASK[concept]) for _ in range(EXAMPLES)])


zebras = np.array([photo("stripes") for _ in range(100)])
h1, h2, _ = forward(zebras)
# slope of the zebra score with respect to the first hidden layer
gradient = ((h2 > 0) * W[2][:, 0]) @ W[1].T
scores, accuracy = {}, {}
for concept in ASK:
    runs = [concept_vector(forward(photos(concept))[0], forward(photos("random"))[0])
            for _ in range(RUNS * (3 if concept == "random" else 1))]
    scores[concept] = np.array([np.mean(gradient @ vector > 0) for vector, _ in runs])
    accuracy[concept] = np.mean([a for _, a in runs])
X_new, y_new = animals(400, 0.5, 0.5)

# --- draw ---------------------------------------------------------------
examples, others = photos(CONCEPT), photos("random")
A, B = forward(examples)[0], forward(others)[0]
vector, _ = concept_vector(A, B)
centre = np.r_[A, B].mean(0)
rest = np.r_[A, B] - centre
rest -= np.outer(rest @ vector, vector)
# main spread at right angles to the concept vector
side = np.linalg.svd(rest, full_matrices=False)[2][0]
view = np.c_[vector, side]

fig, ax = plt.subplot_mosaic([["photos", "photos"], ["space", "scores"]], figsize=(10, 7.5),
                             height_ratios=[1, 1.3],
                             layout="constrained")
strip = np.block([[im.reshape(SIZE, SIZE) for im in group[:9]] for group in (examples, others, zebras)])
ax["photos"].imshow(strip, cmap="gray", vmin=0, vmax=1)
ax["photos"].set_xticks([])
ax["photos"].set_yticks([6, 18, 30], [CONCEPT, "random", "zebras"])
ax["photos"].hlines([11.5, 23.5], -0.5, 107.5, color="C3", lw=2)
ax["photos"].vlines(np.arange(1, 9) * 12 - 0.5, -0.5, 35.5, color="C3", lw=1)
ax["photos"].grid(False)
ax["space"].scatter(*((B - centre) @ view).T, s=16, color="C0", label="random photos")
ax["space"].scatter(*((A - centre) @ view).T, s=16, color="C1", label=f"photos: {CONCEPT}")
arrows = gradient / np.linalg.norm(gradient, axis=1, keepdims=True) @ view
ax["space"].quiver(*((h1[:30] - centre) @ view).T, *arrows[:30].T,
                   color=np.where(arrows[:30, 0] > 0, "C2", "C7"), width=0.004)
ax["space"].set(title="hidden layer; arrows: what makes a zebra photo more zebra",
                xlabel="along the concept vector",
                ylabel="main spread at right angles")
ax["space"].legend()
names = list(ASK)
mean, spread = scores["random"].mean(), scores["random"].std(ddof=1)
ax["scores"].axvspan(max(0, mean - spread), min(1, mean + spread), color="0.6", alpha=0.25,
                     label="random against random")
print(f"network accuracy on unbiased photos: {np.mean((forward(X_new)[2] > 0) == y_new):.1%}")
for i, name in enumerate(names):
    p = welch_p_value(scores[name], scores["random"])
    ax["scores"].barh(i, scores[name].mean(), 0.6, color="tab:purple" if p < 0.01 else "0.6", alpha=0.7)
    ax["scores"].plot(scores[name], i + np.linspace(-0.2, 0.2, len(scores[name])), "k.", ms=4)
    print(f"{name:<8} TCAV {scores[name].mean():.2f} +- {scores[name].std(ddof=1):.2f}   p = {p:.4f}   "
          f"concept classifier {accuracy[name]:.0%}")
ax["scores"].set(yticks=range(5), yticklabels=names, xlabel="TCAV score (purple: p < 0.01)",
                 title="one dot per run")
ax["scores"].invert_yaxis()
ax["scores"].legend(loc="lower right", frameon=True)
plt.show()
