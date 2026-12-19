"""Segment Anything in miniature: one slow encoder, many fast answers to clicks.

Not SAM's neural network: the "embedding" is a smoothed colour, and a mask is everything that
can be reached from the click without crossing a colour jump larger than tau.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

# --- knobs (same as on the page) ---------------------------------------
NOISE = 0.05
CLICKS = [(50, 52)]   # points to include (x, y); add (52, 38), the truck's window
EXCLUDE = []          # points to exclude; try [(25, 34)], the sign, together with two clicks
DELTA = 0.04          # shift of the threshold in the stability test
SEED = 0

W, H, TAU_MAX, BINS = 112, 66, 0.75, 150
taus = np.arange(BINS) / BINS * TAU_MAX
y, x = np.mgrid[:H, :W] + 0.5


def disc(a, b, r):
    return (x - a)**2 + (y - b)**2 < r * r


def box(a, b, c, d):
    return (x >= a) & (x < c) & (y >= b) & (y < d)


def draw_picture(rng):
    """A truck in front of a house. Returns noisy colours and the number of the part at every pixel."""
    parts = [(x > 0, (0.74, 0.86, 0.97)), (y > 36 + 2 * np.sin(x / 13), (0.25, 0.52, 0.22)),     # sky, grass
             (y > 47, (0.78, 0.77, 0.74)), (box(76, 20, 104, 44), (0.88, 0.62, 0.42)),           # road, house
             ((y >= 9) & (y < 20) & (abs(x - 90) < 4 + (y - 9) * 1.3), (0.6, 0.3, 0.3)),         # roof
             (box(86, 30, 93, 42), (0.6, 0.38, 0.22)), (box(96, 25, 102, 32), (0.62, 0.66, 0.6)),
             (box(10, 24, 44, 52) | box(44, 32, 60, 52), (0.68, 0.16, 0.14)),                    # truck
             (box(48, 35, 57, 42), (0.52, 0.36, 0.44)), (box(16, 29, 34, 39), (0.9, 0.4, 0.2)),
             (disc(21, 52, 7), (0.26, 0.1, 0.12)), (disc(50, 52, 7), (0.26, 0.1, 0.12)),         # tyres
             (disc(21, 52, 3.4), (0.45, 0.28, 0.3)), (disc(50, 52, 3.4), (0.45, 0.28, 0.3))]     # hubcaps
    image, part = np.zeros((H, W, 3)), np.zeros((H, W), int)
    for k, (where, color) in enumerate(parts):
        image[where], part[where] = color, k
    return image + rng.normal(0, NOISE, image.shape), part


def encode(image):
    """Slow part, once per image: smooth inside regions, then link pixels by the smallest colour jumps."""
    for _ in range(3):                                            # average over similar neighbours only
        padded = np.pad(image, ((2, 2), (2, 2), (0, 0)), constant_values=99)
        total, weight = 0, 0
        for dy in range(5):
            for dx in range(5):
                other = padded[dy:dy + H, dx:dx + W]
                w = np.exp(-((other - image)**2).sum(-1, keepdims=True) / 0.02)
                total, weight = total + w * other, weight + w
        image = total / weight
    pixel = np.arange(H * W).reshape(H, W)
    rows = np.r_[pixel[:, :-1].ravel(), pixel[:-1].ravel()]       # every pixel and its right neighbour,
    cols = np.r_[pixel[:, 1:].ravel(), pixel[1:].ravel()]         # then every pixel and the one below
    flat = image.reshape(-1, 3)
    jumps = np.linalg.norm(flat[rows] - flat[cols], axis=1) + 1e-9   # zero would mean "no link"
    return minimum_spanning_tree(coo_matrix((jumps, (rows, cols)), shape=(H * W, H * W))).tocsr()


def largest_jump(tree, click):
    """For every pixel: the largest jump on the best way from the click (it runs along the tree)."""
    start = int(click[1]) * W + int(click[0])
    order, parent = breadth_first_order(tree, start, directed=False)
    step = np.asarray(tree[parent[order[1:]], order[1:]] + tree[order[1:], parent[order[1:]]]).ravel()
    d = np.zeros(H * W)
    for i, s in zip(order[1:], step):
        d[i] = max(d[parent[i]], s)
    return d.reshape(H, W)


def flat_stretches(d, lowest=0.0):
    """Ranges of tau where the mask keeps its size (within 5 %): each is one possible answer."""
    area = (d[None] <= taus[:, None, None]).sum((1, 2))
    found = []
    for i in range(int(np.ceil(lowest / TAU_MAX * BINS)), BINS):
        j = i + np.argmax(np.r_[area[i:] > 1.05 * area[i], True]) - 1
        if 12 <= area[i] < H * W / 2 and j - i >= 4:
            found.append((i, j))
    keep = []
    for i, j in sorted(found, key=lambda r: r[0] - r[1]):         # longest first, no overlaps
        if all(j < a or i > b for a, b in keep):
            keep.append((i, j))
    return area, sorted((taus[i], taus[j] + TAU_MAX / BINS) for i, j in keep), keep


def answer(tree):
    """Fast part, per prompt: up to three masks for one click, one mask for several."""
    each = [largest_jump(tree, c) for c in CLICKS]
    d = np.min(each, 0)
    lowest = max(each[0][int(b), int(a)] for a, b in CLICKS)      # all clicks must be connected
    for c in EXCLUDE:                                             # cut out the smallest stable region there
        e = largest_jump(tree, c)
        first = flat_stretches(e)[1][0]
        d = np.where(e <= np.mean(first), 9, d)
    area, stretches, _ = flat_stretches(d, lowest)
    single = len(CLICKS) + len(EXCLUDE) == 1
    best = sorted(sorted(stretches, key=lambda s: s[0] - s[1])[:3]) if single else stretches[:1]
    return d, area, best


image, part = draw_picture(np.random.default_rng(SEED))
t0 = time.perf_counter()
tree = encode(image)
t1 = time.perf_counter()
d, area, stretches = answer(tree)
t2 = time.perf_counter()
print(f"encoder: {1000 * (t1 - t0):.0f} ms once, answer: {1000 * (t2 - t1):.0f} ms per prompt")

objects = {"front hubcap": [13], "front tyre": [11], "whole front wheel": [11, 13], "truck": range(7, 14),
           "sign": [9], "truck window": [8], "house": [3, 4, 5, 6], "roof": [4], "door": [5],
           "truck without sign": [7, 8, 10, 11, 12, 13]}
fig, axes = plt.subplots(1, 4, figsize=(11, 2.4), layout="constrained", width_ratios=[1, 1, 1, 0.9])
for ax in axes[:3]:
    ax.axis("off")
for ax, (a, b) in zip(axes, stretches):
    tau = (a + b) / 2
    mask = d <= tau
    true = {k: np.isin(part, list(v)) for k, v in objects.items()}
    iou = {k: (mask & v).sum() / (mask | v).sum() for k, v in true.items()}
    name = max(iou, key=iou.get)
    stability = (d <= tau - DELTA).sum() / (d <= tau + DELTA).sum()
    print(f"tau {a:.2f}-{b:.2f}: {name:<18} {mask.sum():5d} pixels, "
          f"stability {stability:.2f}, IoU {iou[name]:.2f}")
    blue, pale = 0.55 * image + 0.45 * np.array([0.1, 0.3, 0.8]), 0.5 * image + 0.45
    ax.imshow(np.clip(np.where(mask[..., None], blue, pale), 0, 1))
    ax.contour(mask, [0.5], colors="C0", linewidths=1.5)
    ax.plot(*np.transpose(CLICKS), "o", color="C2", mec="w")
    if EXCLUDE:
        ax.plot(*np.transpose(EXCLUDE), "X", color="C3", mec="w")
    ax.set_title(f"{name}, stability {stability:.2f}", fontsize=9)
    axes[3].axvspan(a, b, color="C0", alpha=0.15)
axes[3].semilogy(taus, np.maximum(area, 1))
axes[3].set(xlabel="largest allowed colour jump", ylabel="mask size (pixels)", ylim=(8, 1e4))
plt.show()
