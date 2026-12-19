"""Semantic & instance segmentation: context tells what, detail tells where.

A small per-pixel network labels meadow, water and sheep from averages over blocks of
1x1 to 8x8 pixels (stand-ins for the maps of a U-Net). Then touching sheep are separated.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage

# --- knobs (same as on the page) ---------------------------------------
NOISE = 50            # colour noise (0-255 scale)
CROWDING = 0.8        # 0 = sheep anywhere, 1 = one dense flock
STEPS = 220           # training steps
SEED = 4

H, W, HIDDEN = 56, 96, 10
COLORS = np.array([[96, 150, 70], [70, 110, 165], [205, 198, 180]])   # meadow, water, sheep
FEATURES = {"fine only": [1], "coarse only": [8], "coarse + fine": [1, 2, 4, 8]}
rng = np.random.default_rng(SEED)
v, u = np.mgrid[:H, :W]


def picture():
    """Noisy colours, class of every pixel, and number of the sheep (-1 = none)."""
    phase, upside, sheep = rng.uniform(0, 6), rng.random() < 0.5, []
    flock = np.array([W, H]) * rng.uniform([0.35, 0.4], [0.65, 0.6])
    for _ in range(400):
        r, anywhere = rng.uniform(4.5, 7.5), rng.uniform(0, [W, H])
        c = (1 - CROWDING) * anywhere + CROWDING * rng.normal(flock, [13, 9])
        fits = (c > r).all() and (c < np.array([W, H]) - r).all()
        if len(sheep) < 9 and fits and all(np.hypot(*(c - d)) > 0.88 * (r + q) for d, q in sheep):
            sheep.append((c, r))
    shore = (H - v if upside else v) - 9 - 5 * np.sin(u / 14 + phase)
    label, who = (shore < 0).astype(int), np.full((H, W), -1)
    for k, (c, r) in enumerate(sheep):
        inside = np.hypot(u + 0.5 - c[0], v + 0.5 - c[1]) < r
        label[inside], who[inside] = 2, k
    light = 1 + 0.1 * np.sin(u / 17 + v / 23 + phase)
    rgb = COLORS[label] * light[..., None] + rng.normal(0, NOISE, (H, W, 3))
    return rgb / 128 - 1, label, who


def block_average(rgb, s):
    """Average over s x s blocks, then enlarge back to full size with smooth transitions."""
    if s == 1:
        return rgb
    small = rgb.reshape(H // s, s, W // s, s, 3).mean((1, 3))
    where = [(v + 0.5) / s - 0.5, (u + 0.5) / s - 0.5]
    return np.stack([ndimage.map_coordinates(small[..., c], where, order=1, mode="nearest")
                     for c in range(3)], -1)


def features(rgb, sizes):
    maps = [block_average(rgb, s) for s in sizes] + [np.ones((H, W, 1))]
    return np.concatenate(maps, -1).reshape(H * W, -1)


def forward(net, x):
    h = np.c_[np.tanh(x @ net[0]), np.ones(len(x))]
    e = np.exp(h @ net[1])
    return h, e / e.sum(1, keepdims=True)


def train(x, y):
    """Two 1x1 convolutions = the same small network at every pixel."""
    net = [rng.normal(0, 1 / np.sqrt(x.shape[1] - 1), (x.shape[1], HIDDEN)),
           rng.normal(0, 0.3, (HIDDEN + 1, 3))]
    speed = [np.zeros_like(w) for w in net]
    for t in range(STEPS):
        i = rng.integers(len(x), size=96)
        h, p = forward(net, x[i])
        e = p - np.eye(3)[y[i]]                                      # slope of the cross-entropy
        grads = [x[i].T @ (e @ net[1][:HIDDEN].T * (1 - h[:, :HIDDEN]**2)), h.T @ e]
        for w, s, g in zip(net, speed, grads):
            s[:] = 0.9 * s - 0.25 * (1 - t / STEPS) * g / len(i)
            w += s
    return net


def patches(mask):
    """Every connected patch of at least 15 pixels is one object; -1 elsewhere."""
    lab, n = ndimage.label(mask)
    big = np.bincount(lab.ravel(), minlength=n + 1) >= 15
    big[0] = False
    return np.where(big[lab], np.cumsum(big)[lab] - 1, -1)


def centres(mask):
    """Peaks of the distance to the border are centres; pixels join the nearest one."""
    patch = patches(mask)
    depth = ndimage.uniform_filter(ndimage.distance_transform_edt(np.pad(patch >= 0, 1))[1:-1, 1:-1], 3)
    top = (depth == ndimage.maximum_filter(depth, 3)) & (depth > 2) & (patch >= 0)
    peaks = []
    for y, x in sorted(np.argwhere(top), key=lambda q: -depth[tuple(q)]):
        if all(patch[a, b] != patch[y, x] or np.hypot(a - y, b - x) > 0.95 * depth[a, b] + 0.6 * depth[y, x]
               for a, b in peaks):
            peaks.append((y, x))
    if not peaks:
        return patch
    far = [np.where(patch == patch[a, b], np.hypot(v - a, u - b) / depth[a, b], np.inf) for a, b in peaks]
    return np.where(patch >= 0, np.argmin(far, 0), -1)


def panoptic_quality(found, true):
    """Sum of the IoUs of matched objects / (matched + half of all unmatched ones)."""
    n, m, good = found.max() + 1, true.max() + 1, []
    for a in range(n):
        for b in range(m):
            iou = ((found == a) & (true == b)).sum() / ((found == a) | (true == b)).sum()
            if iou > 0.5:
                good.append(iou)
    return sum(good) / ((n + m) / 2), n, len(good)


# --- train on three pictures, test on a new one -------------------------
train_set, (rgb, label, who) = [picture() for _ in range(3)], picture()
near = ndimage.maximum_filter(label, 5) != ndimage.minimum_filter(label, 5)     # within 2 px of a border
result = {}
print(f"{who.max() + 1} sheep\n{'features':<15}{'mean IoU':>9}{'water':>7}{'borders':>9}"
      f"{'PQ patches':>12}{'PQ centres':>12}")
for name, sizes in FEATURES.items():
    net = train(np.concatenate([features(p[0], sizes) for p in train_set]),
                np.concatenate([p[1].ravel() for p in train_set]))
    guess = forward(net, features(rgb, sizes))[1].argmax(1).reshape(H, W)
    iou = [((guess == k) & (label == k)).sum() / ((guess == k) | (label == k)).sum() for k in range(3)]
    obj = [patches(guess == 2), centres(guess == 2)]
    pq = [panoptic_quality(o, who) for o in obj]
    result[name] = guess, np.mean(iou), obj, pq
    border = (guess == label)[near].mean()
    print(f"{name:<15}{np.mean(iou):9.2f}{iou[1]:7.2f}{border:9.0%}{pq[0][0]:12.2f}{pq[1][0]:12.2f}")

# --- figure -------------------------------------------------------------
classes = ListedColormap(["#7fb069", "#3b7dd8", "#f0b429"])
objects = ListedColormap(["#d8d8d8", *plt.cm.tab10.colors, *plt.cm.Dark2.colors])
fig, axes = plt.subplots(2, 4, figsize=(11, 4.1), layout="constrained")
shown = [(np.clip((rgb + 1) / 2, 0, 1), None, "new picture"), (label, classes, "truth")]
shown += [(g, classes, f"{k}: mean IoU {m:.2f}") for k, (g, m, *_) in result.items()]
_, _, obj, pq = result["coarse + fine"]
for o, (q, n, good), how in zip(obj, pq, ["patches", "centres"]):
    shown.append((np.where(o < 0, 0, o % 18 + 1), objects, f"{how}: {n} objects, {good} right, PQ {q:.2f}"))
shown.append((np.where(who < 0, 0, who + 1), objects, f"true sheep: {who.max() + 1}"))
for ax, (image, cmap, title) in zip(axes.flat, shown):
    ax.imshow(image, cmap=cmap, vmin=0, vmax=cmap.N - 1 if cmap else None, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
plt.show()
