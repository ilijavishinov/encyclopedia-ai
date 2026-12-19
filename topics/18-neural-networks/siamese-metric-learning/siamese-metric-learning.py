"""Siamese networks & metric learning: recognise new people from one photo.

A 'face' is a curve of 16 numbers, and every photo of it has different lighting.
A small network learns from pairs of photos which differences to ignore. It is
then tested on people who were not in the training set.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOSS = "contrastive"  # contrastive, triplet, semi-hard (triplet with semi-hard negatives)
TRAINING_PEOPLE = 20  # 2 to 40
EMBEDDING = 4         # numbers per embedding: 2, 4 or 8
LIGHTING = 1.5        # strength of the lighting changes, 0 to 3
STEPS = 400
SEED = 1

D, NEW_PEOPLE, PHOTOS, HIDDEN = 16, 6, 20, 32
MARGIN = 2.0 if LOSS == "contrastive" else 1.0
rng = np.random.default_rng(SEED)


def make_faces(n):
    """Smooth random curves: four waves with random sizes."""
    angle = 2 * np.pi * np.outer(np.arange(1, 5), np.arange(D)) / D
    return rng.normal(0, 0.5, (n, 4)) @ np.cos(angle) + rng.normal(0, 0.5, (n, 4)) @ np.sin(angle)


def photos(faces, n):
    """n photos of each face: the curve is shifted, tilted and bent by the light, plus noise."""
    u = np.linspace(-1, 1, D)
    light = rng.normal(0, LIGHTING, (len(faces), n, 3)) @ np.array([np.ones(D), u, u**2 - 0.4])
    return faces[:, None] + light + rng.normal(0, 0.25, (len(faces), n, D))


def embed(x):
    return np.tanh(x @ W1 + b1) @ W2 + b2


def pair_gradient(Z, person):
    """How to move every embedding: matching pairs together, others apart up to the margin."""
    diff = Z[:, None] - Z[None]                        # all pairs at once
    d = np.sqrt((diff**2).sum(-1)) + 1e-9
    same = person[:, None] == person[None]
    push = -np.maximum(0, MARGIN - d) / d * ~same
    weight = same * (~same).sum() / (same.sum() - len(Z)) + push  # both kinds of pairs count equally
    return 2 * (weight[..., None] * diff).sum(1) * 4 / (len(Z) * (len(Z) - 1))


def triplet_gradient(Z, person):
    """Anchor closer to its match than to a non-match, by a margin."""
    d2 = ((Z[:, None] - Z[None])**2).sum(-1)
    G, count = np.zeros_like(Z), 0
    for a in range(len(Z)):
        others = np.flatnonzero(person != person[a])
        for p in np.flatnonzero(person == person[a]):
            if p == a:
                continue
            count += 1
            n = rng.choice(others)
            if LOSS == "semi-hard":                    # farther than the match, but within the margin
                candidates = others[(d2[a, others] > d2[a, p]) & (d2[a, others] < d2[a, p] + MARGIN)]
                if len(candidates):
                    n = candidates[d2[a, candidates].argmin()]
            if d2[a, p] - d2[a, n] + MARGIN > 0:
                G[a] += 2 * (Z[n] - Z[p])
                G[p] -= 2 * (Z[a] - Z[p])
                G[n] += 2 * (Z[a] - Z[n])
    return G / count


# --- train with Adam: both photos go through the same weights -----------
people = make_faces(TRAINING_PEOPLE)
W1, b1 = rng.normal(0, D**-0.5, (D, HIDDEN)), np.zeros(HIDDEN)
W2, b2 = rng.normal(0, HIDDEN**-0.5, (HIDDEN, EMBEDDING)), np.zeros(EMBEDDING)
params = [W1, b1, W2, b2]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
for step in range(1, STEPS + 1):
    batch = rng.permutation(TRAINING_PEOPLE)[:8]
    x, person = photos(people[batch], 4).reshape(-1, D), np.repeat(batch, 4)
    h = np.tanh(x @ W1 + b1)
    dZ = (pair_gradient if LOSS == "contrastive" else triplet_gradient)(h @ W2 + b2, person)
    dh = (dZ @ W2.T) * (1 - h**2)
    for p, g, mi, vi in zip(params, [x.T @ dh, dh.sum(0), h.T @ dZ, dZ.sum(0)], m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= 0.005 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)

# --- test on new people -------------------------------------------------
X = photos(make_faces(NEW_PEOPLE), PHOTOS)
Z = embed(X)


def one_shot_accuracy(F):
    """Each photo in turn serves as the only reference; name all the other photos."""
    d = np.linalg.norm(F[:, :, None, None] - F[None, None], axis=-1)  # person, photo, ref. person, ref. photo
    right = d.argmin(2) == np.arange(NEW_PEOPLE)[:, None, None]
    return right[:, ~np.eye(PHOTOS, dtype=bool)].mean()


def pair_distances(F):
    flat, who = F.reshape(-1, F.shape[-1]), np.repeat(np.arange(NEW_PEOPLE), PHOTOS)
    i, j = np.triu_indices(len(flat), 1)
    d = np.linalg.norm(flat[i] - flat[j], axis=1)
    return d[who[i] == who[j]], d[who[i] != who[j]]


def to_plane(F):
    """First two principal components, for drawing."""
    flat = F.reshape(-1, F.shape[-1]) - F.mean((0, 1))
    return (flat @ np.linalg.svd(flat, full_matrices=False)[2][:2].T).reshape(NEW_PEOPLE, PHOTOS, 2)


# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 7.5), height_ratios=[1.7, 1], layout="constrained")
for (top, bottom), F, name in zip(axes.T, [X, Z], ["raw measurements", "learned embedding"]):
    for i, points in enumerate(to_plane(F)):
        top.scatter(*points.T, s=22, color=f"C{i}", edgecolor="white", lw=0.5, label=f"new person {i + 1}")
    top.set(title=f"{name}: {one_shot_accuracy(F):.0%} named correctly", xticks=[], yticks=[])
    same, different = pair_distances(F)
    bins = np.linspace(0, max(same.max(), different.max()), 28)
    bottom.hist(different, bins, density=True, color="C7", alpha=0.55, label="different people")
    bottom.hist(same, bins, density=True, color="C5", alpha=0.55, label="same person")
    bottom.set(xlabel=f"distance between two photos ({name})", yticks=[])
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=6)
axes[1, 1].legend(loc="upper right")

print(f"trained on          {TRAINING_PEOPLE} people with the {LOSS} loss, embedding size {EMBEDDING}")
print(f"name a new person   raw distance {one_shot_accuracy(X):.0%}, "
      f"learned distance {one_shot_accuracy(Z):.0%}, "
      f"guessing {1 / NEW_PEOPLE:.0%}")
for name, F in [("raw", X), ("learned", Z)]:
    same, different = pair_distances(F)
    print(f"{name + ' distance':<19} same person {same.mean():.2f}, "
          f"different people {different.mean():.2f} on average")
plt.show()
