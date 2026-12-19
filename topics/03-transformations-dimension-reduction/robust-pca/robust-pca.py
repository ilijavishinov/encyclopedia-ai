"""Robust PCA: split a matrix into a low-rank part and sparse errors.

A toy surveillance video: robust PCA separates the hallway from the walker
and from corrupted pixels, while ordinary PCA smears them into the background.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FRAME = 14          # video frame shown (1 to 36)
WALKER = "walk"     # "walk", "stop" (stands still for two thirds of the video) or "none"
CORRUPTED = 0.06    # fraction of pixels replaced by pure black or white
RANK = 2            # true rank of the background
LAMBDA = 1.0        # price of an error, relative to 1 / sqrt(max(m, n))
ITERATIONS = 600    # upper limit for the solver
SEED = 0

H, W, N = 14, 20, 36    # picture height, width, number of frames
rng = np.random.default_rng(SEED)
y, x = np.divmod(np.arange(H * W), W)


def make_video():
    """Column t is frame t. Background = fixed scene + light patterns that flicker over time."""
    scene = 0.35 + 0.25 * y / H
    scene = scene + 0.25 * ((x > 2) & (x < 7) & (y > 1) & (y < 7)) - 0.2 * ((x > 12) & (x < 17) & (y > 3))
    t = np.arange(N)
    background = np.outer(scene, np.ones(N))
    for _ in range(RANK - 1):
        a, b = rng.uniform(0.12, 0.47, 2)
        c, d, h = rng.uniform(0, 2 * np.pi, 3)
        pattern = np.cos(a * x + c) * np.cos(b * y + d)
        background += 0.16 / np.sqrt(RANK - 1) * np.outer(pattern, np.sin(rng.uniform(0.1, 0.6) * t + h))
    video = background.copy()
    if WALKER != "none":
        left = np.minimum(9, t - 3) if WALKER == "stop" else np.round(-3 + t * (W + 3) / (N - 1))
        body = (x[:, None] >= left) & (x[:, None] < left + 3) & ((y >= 6) & (y < 13))[:, None]
        video = np.where(body, np.where(y[:, None] < 8, 0.95, 0.02), video)
    broken = rng.uniform(size=video.shape) < CORRUPTED
    video[broken] = rng.integers(0, 2, broken.sum())
    return video, background


def shrink(values, amount):
    """Soft threshold: pull everything toward zero by a fixed amount."""
    return np.sign(values) * np.maximum(np.abs(values) - amount, 0)


def robust_pca(D, lam, tol=1e-6):
    """Principal component pursuit with ADMM: min |L|_* + lam |S|_1 subject to L + S = D."""
    mu = D.size / (4 * np.abs(D).sum())
    S, Y = np.zeros_like(D), np.zeros_like(D)
    for step in range(1, ITERATIONS + 1):
        U, s, Vt = np.linalg.svd(D - S + Y / mu, full_matrices=False)
        L = U * shrink(s, 1 / mu) @ Vt                  # shrink the singular values: low rank
        S = shrink(D - L + Y / mu, lam / mu)            # shrink the entries: sparse
        gap = D - L - S
        Y += mu * gap                                   # running tally of what does not add up
        if np.linalg.norm(gap) < tol * np.linalg.norm(D):
            break
    return L, S, step


def pca(D, rank):
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    return U[:, :rank] * s[:rank] @ Vt[:rank]


# --- compute ------------------------------------------------------------
D, B = make_video()
L, S, steps = robust_pca(D, LAMBDA / np.sqrt(max(D.shape)))
P = pca(D, RANK)                                        # ordinary PCA is told the true rank


def background_error(estimate):
    return np.linalg.norm(estimate - B) / np.linalg.norm(B)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 3, figsize=(9.5, 8), layout="constrained", height_ratios=[1, 1, 0.9])
gray, red_blue = dict(cmap="gray", vmin=0, vmax=1), dict(cmap="RdBu_r", vmin=-0.8, vmax=0.8)
panels = [(D, "video", gray), (L, "robust PCA: background", gray), (S, "robust PCA: errors", red_blue),
          (B, "true background", gray), (P, "PCA: background", gray), (D - P, "PCA: what is left", red_blue)]
for a, (image, title, style) in zip(ax.flat, panels):
    a.imshow(image[:, FRAME - 1].reshape(H, W), **style)
    a.set(title=title, xticks=[], yticks=[])
    a.grid(False)
gs = ax[2, 0].get_gridspec()
for a in ax[2]:
    a.remove()
bars = fig.add_subplot(gs[2, :])
number = np.arange(1, 17)
sizes = {name: np.linalg.svd(A, compute_uv=False)[:16] for name, A in [("video", D), ("robust", L), ("true", B)]}
bars.bar(number, sizes["video"], 0.8, color="0.8", label="video")
bars.bar(number, np.maximum(sizes["robust"], 1e-9), 0.45, color="C0", label="background found by robust PCA")
real = sizes["true"] > 0.01
bars.scatter(number[real], sizes["true"][real], s=60, facecolors="none", edgecolors="k", label="true background", zorder=3)
bars.set(yscale="log", ylim=(1e-2, None), xlabel="singular value number", ylabel="size")
bars.legend(ncols=3, loc="upper right")

found, wrong = np.abs(S) > 0.02, np.abs(D - B) > 1e-12
print(f"background error: robust PCA {background_error(L):.2%}, ordinary PCA {background_error(P):.2%}")
print(f"rank found {np.linalg.matrix_rank(L, tol=1e-3)}, true rank {np.linalg.matrix_rank(B)}")
print(f"pixels flagged as errors {found.mean():.1%}, truly wrong {wrong.mean():.1%}")
print(f"iterations {steps}")
plt.show()
