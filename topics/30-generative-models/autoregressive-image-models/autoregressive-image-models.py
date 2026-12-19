"""Autoregressive image models: paint an image one pixel at a time.

Trains one logistic regression per pixel on the earlier pixels it can see,
measures the cost in bits per pixel, and samples new images pixel by pixel.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FIELD = 11         # receptive field: how many pixels around it a pixel sees (0, 1, 2, 4, 11 = all)
ROWS_GIVEN = 0     # rows of a real test image given as a prompt
TEMPERATURE = 1.0
SEED = 11
PIXEL = (6, 9)     # row and column of the pixel whose weights are shown

S = 12             # images are S x S, black and white
D = S * S
rng = np.random.default_rng(SEED)


def make_creatures(n):
    """Left half: a smooth random blob. Right half: its mirror image. 1% of the pixels are flipped."""
    noise = rng.normal(size=(n, S + 2, S // 2 + 2))
    left = np.zeros((n, S, S // 2))
    for i in range(3):
        for j in range(3):
            left += noise[:, i:i + S, j:j + S // 2] * (0.7 if i == j == 1 else 0.38)
    row, col = np.mgrid[:S, :S // 2]
    left += 1.5 - 0.42 * np.hypot((row - 5.5) * 0.9, col - 5.5)   # dense in the middle, empty at the edge
    image = np.where(np.concatenate([left, left[:, :, ::-1]], axis=2) > 0, 1.0, -1.0)
    image[rng.random(image.shape) < 0.01] *= -1
    return image.reshape(n, D)


def visible(field):
    """visible[i, j] = 1 if pixel i may look at pixel j: j comes earlier and lies inside the window."""
    row, col = np.divmod(np.arange(D), S)
    earlier = np.arange(D)[:, None] > np.arange(D)[None, :]
    near = (abs(row[:, None] - row) <= field) & (abs(col[:, None] - col) <= field)
    return (earlier & near & (field > 0)).astype(float)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit(images, field, epochs=8):
    """Logistic regression for all pixels at once, one image per gradient step."""
    W, b, mask = np.zeros((D, D)), np.zeros(D), visible(field)
    for epoch in range(epochs):
        lr = 0.03 * (1 - epoch / epochs) + 0.002
        for x in images:
            error = (x > 0) - sigmoid(W @ x + b)      # the mask keeps W[i, j] = 0 for hidden pixels
            W += lr * np.outer(error, x) * mask
            b += lr * error
    return W, b


def surprise(model, images):
    """Average -log2 p(pixel | earlier pixels) for every pixel position."""
    W, b = model
    return np.logaddexp(0, -images * (images @ W.T + b)).mean(0) / np.log(2)


def sample(model, n, prompt=None, rows=0):
    W, b = model
    x = np.zeros((n, D))
    if rows:
        x[:, :rows * S] = prompt[:n, :rows * S]
    for i in range(rows * S, D):                      # one pixel after another
        p_on = sigmoid((x[:, :i] @ W[i, :i] + b[i]) / TEMPERATURE)
        x[:, i] = np.where(rng.random(n) < p_on, 1, -1)
    return x


def symmetry(images):
    grid = images.reshape(-1, S, S)
    return np.mean(grid == grid[:, :, ::-1])


# --- compute ------------------------------------------------------------
train, test = make_creatures(1500), make_creatures(400)
fields = [0, 1, 2, 4, 11]
models = {f: fit(train, f) for f in {*fields, FIELD}}
bits = {f: surprise(models[f], test) for f in models}
model = models[FIELD]
gallery = sample(model, 12, test, ROWS_GIVEN)
free_samples = sample(model, 500)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8.4), layout="constrained")
top, middle, bottom = fig.subfigures(3, 1, height_ratios=[2, 1.6, 1.1])
for ax, image in zip(top.subplots(2, 6).flat, gallery):
    shade = image.reshape(S, S).copy()
    shade[:ROWS_GIVEN] *= 0.55                        # given rows are drawn paler
    ax.imshow(shade, vmin=-1, vmax=1)
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
top.suptitle(f"samples (receptive field {FIELD}, {ROWS_GIVEN} rows given, temperature {TEMPERATURE})", fontsize=11)

pixel = PIXEL[0] * S + PIXEL[1]
weights = model[0][pixel].reshape(S, S)
limit = max(0.3, abs(weights).max())
panels = [("a test image", test[1].reshape(S, S), "Greys", -1, 1.6),
          ("weights of the marked pixel", weights, "RdBu_r", -limit, limit),
          ("surprise per pixel (bits)", bits[FIELD].reshape(S, S), "Blues", 0, 1)]
for ax, (title, values, cmap, low, high) in zip(middle.subplots(1, 3), panels):
    shown = ax.imshow(values, cmap=cmap, vmin=low, vmax=high)
    ax.set(title=title, xticks=[], yticks=[])
    ax.grid(False)
    if cmap != "Blues":
        ax.add_patch(plt.Rectangle((PIXEL[1] - 0.5, PIXEL[0] - 0.5), 1, 1, fill=False, ec="k", lw=2))
    if cmap != "Greys":
        middle.colorbar(shown, ax=ax, shrink=0.8)

ax = bottom.subplots()
cost = [bits[f].mean() for f in fields]
bars = ax.bar(range(5), cost, 0.6, color=["C0" if f == FIELD else "0.75" for f in fields])
ax.bar_label(bars, fmt="%.3f")
ax.set_xticks(range(5), ["sees nothing", "1 px around", "2 px around", "4 px around", "all earlier"])
ax.set(ylabel="bits per pixel (test)", ylim=(0, 1))

left = np.arange(D) % S < S // 2
print(f"bits per pixel (test)      {bits[FIELD].mean():.3f}")
print(f"left half / right half     {bits[FIELD][left].mean():.2f} / {bits[FIELD][~left].mean():.2f}")
print(f"mirror symmetry of samples {symmetry(free_samples):.1%}   real images {symmetry(test):.1%}")
print(f"pixels on in samples       {np.mean(free_samples > 0):.1%}")
strongest = divmod(int(abs(weights).argmax()), S)
print(f"pixel {PIXEL} listens most to pixel {strongest}; its mirror twin is {(PIXEL[0], S - 1 - PIXEL[1])}")
plt.show()
