"""Style transfer: change the pixels until the filter statistics match a painting.

Instead of a trained network the script uses 27 fixed filters (colour blobs, edges, bars) at three scales.
The content term keeps the coarse layout, the style term matches the Gram matrices.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CONTENT = "house"      # house, face, boat
STYLE = "swirl"        # swirl, dots, stripes, bricks
STATISTIC = "gram"     # gram (which filters fire together) or moments (mean and spread of each filter)
WEIGHT = 0.6           # weight of the style, 0 to 1
START = "content"      # content, noise
STEPS = 150
SEED = 4               # random brush strokes, brick colours and starting noise

SIDE, K = 64, 5        # image side and filter side in pixels
rng = np.random.default_rng(SEED)
noise_table = rng.random((64, 64))


# --- pictures drawn by formula ------------------------------------------
def rand_at(i, j):
    return noise_table[i.astype(int) % 64, j.astype(int) % 64]


def smooth_noise(u, v):
    i, j = np.floor(u), np.floor(v)
    a, b = [t * t * (3 - 2 * t) for t in (u - i, v - j)]
    return ((rand_at(i, j) * (1 - a) + rand_at(i + 1, j) * a) * (1 - b)
            + (rand_at(i, j + 1) * (1 - a) + rand_at(i + 1, j + 1) * a) * b)


def paint(x, y, background, *layers):
    """Later layers cover earlier ones. A layer is (mask, colour)."""
    image = np.ones(x.shape + (3,)) * np.asarray(background)
    for mask, colour in layers:
        image[mask] = colour if np.ndim(colour) == 1 else colour[mask]
    return image


def house(x, y):
    return paint(x, y, (0.62, 0.78, 0.92), (y > 50, (0.4, 0.62, 0.32)),
                 ((x > 13) & (x < 43) & (y >= 32) & (y < 54), (0.92, 0.87, 0.78)),
                 ((((x > 16) & (x < 22)) | ((x > 34) & (x < 40))) & (y > 37) & (y < 44), (0.25, 0.3, 0.45)),
                 ((x > 24) & (x < 32) & (y > 40) & (y < 54), (0.3, 0.2, 0.15)),
                 ((y > 14) & (y < 32) & (abs(x - 28) < (y - 14) * 1.15), (0.65, 0.2, 0.18)),
                 ((x - 51)**2 + (y - 12)**2 < 36, (0.98, 0.85, 0.35)))


def face(x, y):
    head = ((x - 32) / 19)**2 + ((y - 34) / 24)**2 < 1
    mouth = (abs(((x - 32) / 9)**2 + ((y - 43) / 5)**2 - 1) < 0.32) & (y > 44)
    eyes = ((x - 24)**2 + (y - 29)**2 < 8) | ((x - 40)**2 + (y - 29)**2 < 8)
    return paint(x, y, (0.55, 0.68, 0.72), (head, (0.93, 0.74, 0.6)), (head & (y < 18), (0.3, 0.2, 0.12)),
                 ((abs(x - 32) < 1.6) & (y > 30) & (y < 40), (0.75, 0.5, 0.4)), (mouth, (0.7, 0.2, 0.2)),
                 (eyes, (0.15, 0.12, 0.1)))


def boat(x, y):
    return paint(x, y, (0.75, 0.86, 0.93), (y > 50, (0.15, 0.4, 0.55)),
                 ((y > 44) & (y < 54) & (abs(x - 32) < 24 - (y - 44) * 1.1), (0.5, 0.25, 0.18)),
                 ((x <= 31) & (y > 18) & (y < 40) & (31 - x < (y - 18) * 0.6), (0.88, 0.5, 0.3)),
                 ((x >= 33) & (y > 12) & (y < 40) & (x - 33 < (y - 12) * 0.75), (0.97, 0.95, 0.9)),
                 ((x > 31) & (x < 33) & (y > 10) & (y < 46), (0.3, 0.2, 0.12)))


def swirl(x, y):
    radius, angle = np.hypot(y - 26, x - 24), np.arctan2(y - 26, x - 24)
    wave = np.sin(1.05 * radius + 2 * angle + 2.5 * smooth_noise(x / 12, y / 12))
    return paint(x, y, (0.07, 0.12, 0.38), (wave > -0.4, (0.2, 0.38, 0.72)), (wave > 0.35, (0.6, 0.8, 0.95)),
                 ((wave > 0.35) & (smooth_noise(x / 7 + 9, y / 7) > 0.55), (0.97, 0.86, 0.35)))


def dots(x, y):
    i = np.floor(x / 5)
    down = y + (i % 2) * 2.5
    j = np.floor(down / 5)
    colours = np.array([(0.9, 0.25, 0.2), (0.15, 0.4, 0.75), (0.95, 0.7, 0.15), (0.15, 0.6, 0.45)])
    inside = (x - (i + 0.5) * 5)**2 + (down - (j + 0.5) * 5)**2 < 4.4
    return paint(x, y, (0.97, 0.94, 0.86), (inside, colours[(rand_at(i, j) * 4).astype(int)]))


def stripes(x, y):
    t = (x + y) * 0.7071 % 7
    return paint(x, y, (0.85, 0.2, 0.15), (t < 4.6, (0.95, 0.93, 0.85)), (t < 2.6, (0.1, 0.1, 0.12)))


def bricks(x, y):
    row = np.floor(y / 6)
    along = x + (row % 2) * 6
    m = rand_at(np.floor(along / 12) + 7, row)
    return paint(x, y, (0.85, 0.82, 0.76), ((y % 6 >= 1.2) & (along % 12 >= 1.2),
                                           np.stack([0.5 + 0.3 * m, 0.2 + 0.15 * m, 0.14 + 0.08 * m], -1)))


def picture(formula):
    """Average of 2 x 2 points per pixel, so edges are not jagged."""
    y, x = np.mgrid[0.25:SIDE:0.5, 0.25:SIDE:0.5]
    return formula(x, y).reshape(SIDE, 2, SIDE, 2, 3).mean((1, 3))


# --- the fixed "network": one layer of filters at three scales ----------
def make_filters():
    gy, gx = np.mgrid[-2:3, -2:3]
    blob = np.exp(-(gx**2 + gy**2) / 2) / 6.2
    filters = [blob[..., None] * np.eye(3)[c] for c in range(3)]
    for tint in ((1, 1, 1), (1, 0, -1)):               # light-dark edges, then orange-blue edges
        for angle in np.arange(4) * np.pi / 4:
            for phase in (0, np.pi / 2, np.pi):
                across = gx * np.cos(angle) + gy * np.sin(angle)
                g = np.exp(-(gx**2 + gy**2) / 3.5) * np.cos(1.7 * across + phase)
                g -= g.mean()
                filters.append(0.7 * g[..., None] / np.linalg.norm(g) * tint)
    return np.array(filters).reshape(27, -1).T         # (75 inputs, 27 filters)


FILTERS = make_filters()


def window_index(n):
    """For every pixel the flat numbers of the 75 values in its 5 x 5 x 3 window (edges repeat)."""
    rows = np.clip(np.arange(n)[:, None] + np.arange(-2, 3), 0, n - 1)
    pixel = rows[:, None, :, None] * n + rows[None, :, None, :]          # (n, n, 5, 5)
    return (pixel[..., None] * 3 + np.arange(3)).reshape(n * n, -1)


WINDOWS = {n: window_index(n) for n in (64, 32, 16)}


def pyramid(image):
    halves = [image]
    for _ in range(2):
        n = len(halves[-1]) // 2
        halves.append(halves[-1].reshape(n, 2, n, 2, 3).mean((1, 3)))
    return halves


def features(image):
    return np.maximum(image.ravel()[WINDOWS[len(image)]] @ FILTERS, 0)   # (positions, 27)


def gram(F):
    return F.T @ F / len(F)


def loss_and_gradient(image, style_features, content_features):
    content_loss, style_loss, gradients = 0, 0, []
    spread = ((content_features - content_features.mean(0))**2).sum()
    for scale, level in enumerate(pyramid(image)):
        F, S = features(level), style_features[scale]
        if STATISTIC == "gram":
            difference, size = gram(F) - gram(S), (gram(S)**2).sum()
            style_loss += (difference**2).sum() / size / 3
            D = WEIGHT * 4 * F @ difference / len(F) / size / 3
        else:
            mean, sd = F.mean(0), F.std(0) + 1e-4
            d_mean, d_sd, size = mean - S.mean(0), sd - S.std(0), (S.mean(0)**2 + S.std(0)**2).sum()
            style_loss += (d_mean**2 + d_sd**2).sum() / size / 3
            D = WEIGHT * 2 * (d_mean + d_sd * (F - mean) / sd) / len(F) / size / 3
        if scale == 2:                                 # content: position by position, coarse scale only
            content_loss = ((F - content_features)**2).sum() / spread
            D = D + (1 - WEIGHT) * 2 * (F - content_features) / spread
        to_pixels = (D * (F > 0)) @ FILTERS.T          # back through relu and convolution
        total = np.bincount(WINDOWS[len(level)].ravel(), to_pixels.ravel(), level.size)
        gradients.append(total.reshape(level.shape))
    g = gradients[2]
    for finer in gradients[1::-1]:                     # back through the 2 x 2 averages
        g = finer + g.repeat(2, 0).repeat(2, 1) / 4
    return content_loss, style_loss, g


# --- optimise the pixels with Adam --------------------------------------
content, style = picture(globals()[CONTENT]), picture(globals()[STYLE])
style_features = [features(level) for level in pyramid(style)]
content_features = features(pyramid(content)[2])
image = content.copy() if START == "content" else rng.random(content.shape)
m, v, history = np.zeros_like(image), np.zeros_like(image), []
for step in range(1, STEPS + 1):
    content_loss, style_loss, g = loss_and_gradient(image, style_features, content_features)
    history.append((content_loss, style_loss))
    m += 0.1 * (g - m)
    v += 0.01 * (g**2 - v)
    image -= 0.03 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-10)
    np.clip(image, 0, 1, out=image)


def gram_distance(picture):
    pairs = [(gram(features(a)), gram(S)) for a, S in zip(pyramid(picture), style_features)]
    return np.mean([((G - A)**2).sum() / (A**2).sum() for G, A in pairs])


# --- draw ---------------------------------------------------------------
panels = [["content", "style", "result"], ["g content", "g style", "g result"], ["loss"] * 3]
fig, ax = plt.subplot_mosaic(panels, figsize=(9, 8.2), height_ratios=[1.5, 1.5, 1], layout="constrained")
grams = [gram(features(p)) for p in (content, style, image)]
scale = np.sqrt(np.maximum(np.diag(grams[0]), np.diag(grams[1])))
for name, pic, G in zip(("content", "style", "result"), (content, style, image), grams):
    ax[name].imshow(pic)
    ax[name].set_title(name)
    ax["g " + name].imshow(G / np.outer(scale, scale), vmin=0, vmax=1)
    ax["g " + name].set_title(f"Gram matrix: {name}")
    for a in (ax[name], ax["g " + name]):
        a.set(xticks=[], yticks=[])
        a.grid(False)
ax["loss"].semilogy(np.maximum(history, 1e-4), label=["content distance", f"style distance ({STATISTIC})"])
ax["loss"].set(xlabel="step", title="1 = layout lost / no statistic matches")
ax["loss"].legend()

print(f"content distance       {history[-1][0]:.3f}")
print(f"Gram distance to style {gram_distance(image):.3f} (content image: {gram_distance(content):.3f})")
plt.show()
