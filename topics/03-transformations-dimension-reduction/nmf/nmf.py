"""Non-negative matrix factorization (NMF).

Learns the parts of small images (horizontal and vertical bars) with Lee and
Seung's multiplicative updates, and compares them with PCA components.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 16             # number of parts
P_BAR = 0.15       # probability that each of the 16 bars is in an image
NOISE = 0.05
ITERATIONS = 600
SEED = 0

SIZE, N = 8, 300   # images of 8x8 pixels; number of images
rng = np.random.default_rng(SEED)


def all_bars():
    """The 16 true parts, one per column: 8 full rows and 8 full columns of the image."""
    lines = np.eye(SIZE)
    rows = [np.outer(e, np.ones(SIZE)).ravel() for e in lines]
    columns = [np.outer(np.ones(SIZE), e).ravel() for e in lines]
    return np.array(rows + columns).T


def nmf(V):
    """V = W H with only positive numbers. Every update multiplies by (wanted / currently given)."""
    W = rng.uniform(0.1, 0.6, (len(V), K))          # parts, one per column
    H = rng.uniform(0.1, 0.6, (K, V.shape[1]))      # how much of each part every image uses
    errors = [np.sum((V - W @ H)**2)]
    for _ in range(ITERATIONS):
        H *= (W.T @ V) / (W.T @ W @ H + 1e-9)
        W *= (V @ H.T) / (W @ (H @ H.T) + 1e-9)
        errors.append(np.sum((V - W @ H)**2))
    return W, H, np.array(errors)


def pca_components(V, count):
    Vc = V - V.mean(1, keepdims=True)
    return np.linalg.eigh(Vc @ Vc.T / N)[1][:, ::-1][:, :count]


def tiles(columns, per_row):
    """Puts the images stored in the columns side by side, separated by empty pixels."""
    count = columns.shape[1]
    sheet = np.full((-(-count // per_row) * (SIZE + 1) - 1, per_row * (SIZE + 1) - 1), np.nan)
    for k in range(count):
        top, left = k // per_row * (SIZE + 1), k % per_row * (SIZE + 1)
        sheet[top:top + SIZE, left:left + SIZE] = columns[:, k].reshape(SIZE, SIZE)
    return sheet


# --- compute ------------------------------------------------------------
bars = all_bars()
switched_on = rng.uniform(size=(16, N)) < P_BAR
V = np.minimum(bars @ switched_on, 1)               # overlapping bars do not add up
V = V + NOISE * abs(rng.normal(size=V.shape))
W, H, errors = nmf(V)
relative = errors / np.sum(V**2)
pcs = pca_components(V, 8)

# which parts are one clean bar? cosine similarity of every bar with its most similar part
unit_W = W / np.maximum(np.linalg.norm(W, axis=0), 1e-12)
similarity = (bars / np.linalg.norm(bars, axis=0)).T @ unit_W
found = (similarity.max(1) > 0.95).sum()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(8.5, 8.5), height_ratios=[0.85, 1.9, 1.05, 1.6], layout="constrained")
pictures = [
    (f"data: 10 of {N} images, each an overlay of random bars", tiles(V[:, :10], 10), "Blues", 0, 1.3),
    (f"NMF: the {K} parts (columns of W), only adding", tiles(W / W.max(0), -(-K // 2)), "Blues", 0, 1),
    ("PCA: first 8 components (blue = positive, red = negative)", tiles(pcs / abs(pcs).max(0), 8),
     "RdBu", -1, 1)]
for a, (title, sheet, cmap, low, high) in zip(ax, pictures):
    colors = plt.get_cmap(cmap).with_extremes(bad="0.75")      # the separators are NaN: grey
    framed = np.pad(sheet, 1, constant_values=np.nan)
    a.imshow(framed, cmap=colors, vmin=low, vmax=high, interpolation="nearest")
    a.set(title=title, xticks=[], yticks=[])
    a.grid(False)
ax[3].semilogy(relative, color="C0", lw=2)
ax[3].set(title="relative error ‖V − WH‖² / ‖V‖²: it never goes up", xlabel="iteration")

print(f"V                          {V.shape[0]} pixels x {V.shape[1]} images, rank k = {K}")
for i in sorted({min(20, ITERATIONS), ITERATIONS}):
    print(f"after {i:>3} iterations       |V - WH|^2 = {errors[i]:.1f}, relative error {relative[i]:.1%}")
print(f"sparsity of W              {np.mean(W < 0.05 * W.max()):.0%} of the entries below 5% of the largest")
print(f"bars found as a clean part {found} of 16")
plt.show()
