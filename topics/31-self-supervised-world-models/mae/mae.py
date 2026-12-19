"""Masked autoencoder in miniature: hide most of an image and paint it back.

The model is the best possible linear one: from training images it learns how
pixels vary together, and uses that to predict the hidden ones from the visible ones.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "shapes"      # shapes (soft shapes), smooth (random field), fine (fine texture), noise (white noise)
MASKING_RATIO = 0.75   # share of the patches that is hidden, 0.1 to 0.95
PATCH = 4              # patch size in pixels: 1, 2 or 4
TRAINING_IMAGES = 1600  # 25 to 1600
TEST_IMAGES = 100      # the error curve is the average over this many (the page: 8, so a rougher curve)
SEED = 3

SIZE = 16
rng = np.random.default_rng(SEED)
row, col = [a.ravel() for a in np.mgrid[:SIZE, :SIZE]]


def soft_shapes():
    """One to three soft-edged ellipses, lighter or darker than a background gradient."""
    level, slope_x, slope_y = rng.normal(0, [0.3, 0.4, 0.4])
    image = level + slope_x * (col - 7.5) / 8 + slope_y * (row - 7.5) / 8
    for _ in range(rng.integers(1, 4)):
        dx, dy = col - rng.uniform(0, SIZE), row - rng.uniform(0, SIZE)
        rx, ry = rng.uniform(2, 5, 2)
        turn = rng.uniform(0, np.pi)
        u, v = dx * np.cos(turn) + dy * np.sin(turn), -dx * np.sin(turn) + dy * np.cos(turn)
        brightness = rng.choice([-1, 1]) * rng.uniform(0.8, 1.8)
        image += brightness / (1 + np.exp(-4 * (1 - np.hypot(u / rx, v / ry))))
    return image


def make_images(n):
    """n images as rows of 256 pixel values."""
    if FAMILY == "noise":
        return rng.normal(size=(n, SIZE**2))
    if FAMILY == "shapes":
        images = np.array([soft_shapes() for _ in range(n)])
    else:       # a random field: neighbours are similar over about 3 pixels (smooth) or 1 pixel (fine)
        reach = {"smooth": 3, "fine": 1}[FAMILY]
        distance2 = (row[:, None] - row)**2 + (col[:, None] - col)**2
        covariance = np.exp(-distance2 / (2 * reach**2)) + 1e-4 * np.eye(SIZE**2)
        images = rng.normal(size=(n, SIZE**2)) @ np.linalg.cholesky(covariance).T
    return images + rng.normal(0, 0.05, images.shape)


def random_mask(ratio):
    """True = hidden. Whole patches are hidden, not single pixels."""
    per_side = SIZE // PATCH
    hidden = np.zeros(per_side**2, bool)
    hidden[rng.permutation(per_side**2)[:round(ratio * per_side**2)]] = True
    return hidden[row // PATCH * per_side + col // PATCH]


def reconstruct(image, hidden):
    """Start from the average image and correct it by how hidden and visible pixels vary together."""
    visible = ~hidden
    S_vv = covariance[np.ix_(visible, visible)] + 1e-3 * np.eye(visible.sum())
    S_hv = covariance[np.ix_(hidden, visible)]
    result = image.copy()
    result[hidden] = mean[hidden] + S_hv @ np.linalg.solve(S_vv, (image - mean)[visible])
    error = ((result - image)[hidden]**2).sum() / np.diag(covariance)[hidden].sum()
    return result, error            # error as a fraction of the variance: 1 = painting the average image


# --- learn the covariance, then fill in hidden patches ------------------
training = make_images(TRAINING_IMAGES)
mean = training.mean(0)
covariance = np.cov(training.T, bias=True)
covariance = 0.97 * covariance + 0.03 * np.diag(np.diag(covariance))    # a little nearer to "independent"

image = make_images(1)[0]
hidden = random_mask(MASKING_RATIO)
painted, error = reconstruct(image, hidden)
test = make_images(TEST_IMAGES)
ratios = np.linspace(0.1, 0.9, 9)
curve = [np.mean([reconstruct(x, random_mask(r))[1] for x in test]) for r in ratios]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["original", "visible", "painted"], ["curve"] * 3], figsize=(9, 6.8),
                             height_ratios=[1.3, 1], layout="constrained")
reach = 2.2 * np.sqrt(np.diag(covariance).mean())
shown = {"original": image, "visible": np.where(hidden, np.nan, image), "painted": painted}
titles = ["original", f"what the encoder sees ({hidden.mean():.0%} hidden)",
          f"reconstruction (error {error:.0%})"]
for (name, pixels), title in zip(shown.items(), titles):
    ax[name].set_facecolor("0.8")
    ax[name].imshow(pixels.reshape(SIZE, SIZE), vmin=-reach, vmax=reach)
    ax[name].set(title=title, xticks=[], yticks=[])
    ax[name].grid(False)
ax["curve"].plot(ratios, curve, "o-", label=f"average over {TEST_IMAGES} test images")
ax["curve"].plot(MASKING_RATIO, error, "o", ms=9, label="the image and mask above")
ax["curve"].axhline(1, color="0.5", lw=1, ls="--", label="painting the average image")
ax["curve"].set(title=f"error on the hidden pixels ({FAMILY}, {PATCH}x{PATCH} patches)",
                xlabel="masking ratio", ylabel="error, share of the variance",
                ylim=(0, max(1.2, error * 1.1)))
ax["curve"].xaxis.set_major_formatter("{x:.0%}")
ax["curve"].yaxis.set_major_formatter("{x:.0%}")
ax["curve"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)

patches = (SIZE // PATCH)**2
tokens = patches - round(MASKING_RATIO * patches)
print(f"patches hidden          {patches - tokens} of {patches}")
print(f"error on hidden pixels  {error:.1%}")
share = tokens / patches
print(f"encoder tokens          {tokens}: {share:.0%} of the MLP work, {share**2:.0%} of the attention work")
print("masking ratio           " + "".join(f"{r:6.0%}" for r in ratios))
print("average error           " + "".join(f"{e:6.0%}" for e in curve))
plt.show()
