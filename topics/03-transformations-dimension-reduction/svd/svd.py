"""Singular value decomposition (SVD) and low-rank images.

Splits a 64x64 picture into rank-one layers, from the strongest to the
weakest, with a hand-written Jacobi SVD, and rebuilds it from the first k.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

# --- knobs (same as on the page) ---------------------------------------
IMAGE = "face"   # face, text, scene, stripes, noise
K = 5            # rank of the reconstruction, 1 to 64
SEED = 0         # only used by "noise"

N = 64


def make_image(kind):
    """Grey values from 0 to 1. Shapes are drawn 8 times larger and averaged, which gives soft edges."""
    fine = (np.arange(8 * N) + 0.5) / 8
    x, y = np.meshgrid(fine, fine)                            # y points down, as in a picture

    def disc(cx, cy, r):
        return np.hypot(x - cx, y - cy) < r

    def box(left, top, width, height):
        return (x > left) & (x < left + width) & (y > top) & (y < top + height)

    def inside(path):
        return path.contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)

    if kind == "noise":
        return np.random.default_rng(SEED).uniform(size=(N, N))
    if kind == "stripes":                                     # (column) * 1 + 1 * (row): exactly rank 2
        i = np.arange(N)
        return 0.5 + 0.25 * np.sin(i / 4)[:, None] + 0.25 * np.cos(i / 6)
    if kind == "face":
        angle = np.arctan2(y - 34, x - 32)
        smile = (abs(np.hypot(x - 32, y - 34) - 15) < 2) & (angle > 0.2) & (angle < np.pi - 0.2)
        picture = disc(32, 32, 27) & ~disc(22, 24, 5) & ~disc(42, 24, 5) & ~smile
    elif kind == "text":
        letters = TextPath((0, 0), "ML", size=34, prop=FontProperties(weight="bold"))
        low, high = letters.get_extents().get_points()
        corners = (letters.vertices - (low + high) / 2) * [1, -1] + [32, 32]
        picture = inside(Path(corners, letters.codes)) | box(4, 4, 56, 3) | box(4, 57, 56, 3)
    else:                                                     # sky, sun, mountains, two houses
        picture = 0.867 - 0.667 * y / N
        picture[disc(46, 16, 8)] = 1
        picture[inside(Path([(0, 50), (18, 28), (34, 46), (48, 32), (64, 50), (64, 64), (0, 64)]))] = 0.067
        picture[box(8, 52, 10, 12) | box(40, 54, 14, 10)] = 0.533
    return picture.astype(float).reshape(N, 8, N, 8).mean((1, 3))


def jacobi_svd(A, max_sweeps=40):
    """Rotate pairs of columns until all columns are perpendicular. Then A V = U S."""
    US, V = A.copy(), np.eye(A.shape[1])
    for _ in range(max_sweeps):
        rotated = False
        for p in range(A.shape[1] - 1):
            for q in range(p + 1, A.shape[1]):
                a, b, overlap = US[:, p] @ US[:, p], US[:, q] @ US[:, q], US[:, p] @ US[:, q]
                if abs(overlap) <= 1e-12 * np.sqrt(a * b) or a + b < 1e-24:
                    continue                                  # already perpendicular (or both empty)
                rotated = True
                z = (b - a) / (2 * overlap)
                t = (1 if z >= 0 else -1) / (abs(z) + np.sqrt(1 + z * z))
                c = 1 / np.sqrt(1 + t * t)
                turn = np.array([[c, c * t], [-c * t, c]])    # makes columns p and q perpendicular
                US[:, [p, q]] = US[:, [p, q]] @ turn
                V[:, [p, q]] = V[:, [p, q]] @ turn
        if not rotated:
            break
    S = np.linalg.norm(US, axis=0)                            # the lengths are the stretch factors
    order = np.argsort(-S)
    S, US, V = S[order], US[:, order], V[:, order]
    return np.divide(US, S, out=np.zeros_like(US), where=S > 1e-12), S, V


# --- compute ------------------------------------------------------------
A = make_image(IMAGE)
U, S, V = jacobi_svd(A)
A_k = (U[:, :K] * S[:K]) @ V[:, :K].T                         # sum of the first K layers
layer = S[K - 1] * np.outer(U[:, K - 1], V[:, K - 1])
energy = np.cumsum(S**2) / np.sum(S**2)
error = np.linalg.norm(A - A_k) / np.linalg.norm(A)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["A", "A", "A_k", "A_k", "layer", "layer"], ["S", "S", "S", "energy", "energy", "energy"]],
                             figsize=(9, 6.2), height_ratios=[1.35, 1], layout="constrained")
ax["A"].imshow(A, cmap="gray", vmin=0, vmax=1)
ax["A"].set_title("original")
ax["A_k"].imshow(A_k, cmap="gray", vmin=0, vmax=1)
ax["A_k"].set_title(f"first {K} layer{'s' * (K > 1)} (relative error {error:.1%})")
edge = max(abs(layer).max(), 1e-9)
ax["layer"].imshow(layer, cmap="RdBu_r", vmin=-edge, vmax=edge)
ax["layer"].set_title(f"layer {K} alone (blue = negative)")
for key in ("A", "A_k", "layer"):
    ax[key].set(xticks=[], yticks=[])
    ax[key].grid(False)

index = np.arange(1, N + 1)
ax["S"].bar(index[:K], S[:K], color="C0", label="kept")
ax["S"].bar(index[K:], S[K:], color="0.8", label="dropped")
ax["S"].set(title="singular values", xlabel="layer j", ylabel="σ", xlim=(0.3, N + 0.7))
ax["S"].legend()
ax["energy"].plot(index, 100 * energy, color="C0")
ax["energy"].plot(K, 100 * energy[K - 1], "o", color="C0")
ax["energy"].set(title="energy Σσ² of the first k layers (%)", xlabel="layers kept k", xlim=(0.3, N + 0.7), ylim=(0, 105))

dropped = np.sqrt(np.sum(S[K:]**2)) / np.linalg.norm(A)
print(f"image            {IMAGE}, rank k = {K}")
print(f"sigma_1..3       {', '.join(f'{s:.3f}' for s in S[:3])}")
print(f"sigma_k          {S[K - 1]:.3f}")
print(f"energy kept      {energy[K - 1]:.2%}")
print(f"relative error   {error:.2%}   (Eckart-Young, from the dropped sigmas: {dropped:.2%})")
print(f"storage          {K * (2 * N + 1)} / {N * N} numbers ({K * (2 * N + 1) / N**2:.0%})")
difference = abs(S - np.linalg.svd(A, compute_uv=False)).max()
print(f"check            largest difference to np.linalg.svd: {difference:.1e}")
plt.show()
