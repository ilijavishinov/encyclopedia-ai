"""Super-resolution & image restoration by example.

Damages a test image, then repairs it patch by patch: look up training patches that looked the same
after the same damage, and add the detail they had lost. Average many examples, or pick one?
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.textpath import TextPath
from scipy.ndimage import gaussian_filter, zoom

# --- knobs (same as on the page) ---------------------------------------
DAMAGE = "4x smaller"      # 4x smaller, 2x smaller, blurred, noisy
TEST_IMAGE = "shapes"      # shapes (like the training images) or letters (never seen in training)
COMBINE = "average"        # average, pick one
EXAMPLES = 8               # similar examples used (k), 1 to 128
EXPLAIN_INPUT = False      # correct the result until damaging it again gives the input
SEED = 2                   # another test image

SIDE, PATCH = 80, 10       # image side; restored patches of 10 x 10 pixels overlap by 2
FACTOR, BLUR, NOISE = {"4x smaller": (4, 0, 0.005), "2x smaller": (2, 0, 0.005),
                       "blurred": (1, 1.6, 0.005), "noisy": (1, 0, 0.12)}[DAMAGE]
# which pixels of the damaged image describe the surroundings of a patch
LOOK = {"4x smaller": np.arange(-1, 3), "2x smaller": np.arange(-1, 5),
        "blurred": np.arange(-4, 12, 3), "noisy": np.arange(-1, 9)}[DAMAGE]


# --- images -------------------------------------------------------------
def shapes(rng):
    """Twelve overlapping discs, boxes and lines, some of them striped."""
    y, x = np.mgrid[0.25:SIDE:0.5, 0.25:SIDE:0.5]
    image = rng.random() + (rng.random() - 0.5) * x / SIDE + (rng.random() - 0.5) * y / SIDE
    for _ in range(12):
        dx, dy = x - SIDE * rng.random(), y - SIDE * rng.random()
        r, a = rng.uniform(6, 20), rng.uniform(0, np.pi)
        u, w = dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a)
        kind, flat = rng.integers(3), rng.uniform(0.24, 0.84)
        inside = [u**2 + w**2 < r**2, (abs(u) < r) & (abs(w) < r * flat),
                  (abs(w) < 1.6) & (abs(u) < 2 * r)][kind]
        colour, colour2, width = rng.random(), rng.random(), rng.uniform(3.2, 6.2)
        if rng.random() < 0.35 and kind < 2:
            colour = np.where(u % width < width / 2, colour2, colour)
        image = np.where(inside, colour, image)
    return np.clip(image, 0, 1).reshape(SIDE, 2, SIDE, 2).mean((1, 3))


def letters():
    y, x = np.mgrid[0.25:SIDE:0.5, 0.25:SIDE:0.5]
    ink = (y > 70) & (y < 72) & (x > 5) & (x < 75)
    lines = [("Open", 22, 8, 24), ("9 to 17 h", 13, 12, 45), ("closed Sunday", 10, 5, 62)]
    for text, size, left, base in lines:
        outline = TextPath((left, -base), text, size=size)
        ink |= outline.contains_points(np.c_[x.ravel(), -y.ravel()]).reshape(x.shape)
    return np.where(ink, 0.13, 0.91).reshape(SIDE, 2, SIDE, 2).mean((1, 3))


def damage(x):
    if BLUR:
        x = gaussian_filter(x, BLUR, mode="nearest")
    n = SIDE // FACTOR
    return x.reshape(n, FACTOR, n, FACTOR).mean((1, 3))


def enlarge(y):
    """Cubic interpolation back to full size (pixel centres stay where they are)."""
    return y if FACTOR == 1 else zoom(y, FACTOR, order=3, mode="nearest", grid_mode=True)


def first_guess(y):
    return gaussian_filter(y, 1.3, mode="nearest") if DAMAGE == "noisy" else enlarge(y)


# --- patches ------------------------------------------------------------
def surroundings(y, rows, cols):
    """Damaged pixels around each patch, without their mean and contrast. Also returns the contrast."""
    n = len(y)
    r = np.clip((rows // FACTOR)[:, None] + LOOK, 0, n - 1)
    c = np.clip((cols // FACTOR)[:, None] + LOOK, 0, n - 1)
    key = y[r[:, :, None], c[:, None, :]].reshape(len(rows), -1)
    key = key - key.mean(1, keepdims=True)
    contrast = np.sqrt((key**2).mean(1, keepdims=True) + 0.002 + NOISE**2)
    return key / contrast, contrast


def cut(x, rows, cols):
    r = np.clip(rows[:, None] + np.arange(-1, PATCH - 1), 0, SIDE - 1)
    c = np.clip(cols[:, None] + np.arange(-1, PATCH - 1), 0, SIDE - 1)
    return x[r[:, :, None], c[:, None, :]]


rng = np.random.default_rng(1234)
places = np.mgrid[0:SIDE:4, 0:SIDE:4].reshape(2, -1)
keys, details = [], []
for _ in range(10):                                    # 10 training images, each in 4 orientations
    sharp = shapes(rng)
    for x in (sharp, sharp[:, ::-1], sharp.T, sharp[:, ::-1].T):
        y = damage(x)
        y = y + NOISE * rng.normal(size=y.shape)
        key, contrast = surroundings(y, *places)
        keys.append(key)
        details.append(cut(x - first_guess(y), *places) / contrast[:, :, None])
keys, details = np.concatenate(keys), np.concatenate(details)

# --- damage and restore the test image ----------------------------------
test_rng = np.random.default_rng(SEED)
truth = shapes(test_rng) if TEST_IMAGE == "shapes" else letters()
damaged = damage(truth)
damaged = damaged + NOISE * test_rng.normal(size=damaged.shape)
guess = first_guess(damaged)
spots = np.mgrid[0:SIDE:8, 0:SIDE:8].reshape(2, -1)
key, contrast = surroundings(damaged, *spots)
distance = (key**2).sum(1)[:, None] + (keys**2).sum(1) - 2 * key @ keys.T
nearest = np.argsort(distance, 1)[:, :128]
fade = np.minimum(1, np.r_[0.25, 0.75, np.ones(PATCH - 4), 0.75, 0.25])     # patches blend into each other


def restore(k, combine, seed=0):
    chosen = nearest[:, :k]
    if combine == "pick one":
        chosen = np.take_along_axis(chosen, np.random.default_rng(seed).integers(0, k, (len(chosen), 1)), 1)
    detail = details[chosen].mean(1) * contrast[:, :, None]
    total, weight = np.zeros((2, SIDE + 2, SIDE + 2))
    for r, c, d in zip(*spots, detail):
        total[r:r + PATCH, c:c + PATCH] += np.outer(fade, fade) * d
        weight[r:r + PATCH, c:c + PATCH] += np.outer(fade, fade)
    x = np.clip(guess + (total / weight)[1:-1, 1:-1], 0, 1)
    for _ in range(10 if EXPLAIN_INPUT else 0):        # back-projection
        x = np.clip(x + enlarge(damaged - damage(x)), 0, 1)
    return x


def psnr(x):
    return -10 * np.log10(np.mean((x - truth)**2))


def edge_gap(x):
    """How different is the distribution of edge strengths from that of the true image? 0 = same."""
    ours, true = [np.sort(np.hypot(np.diff(a, axis=0)[:, :-1], np.diff(a, axis=1)[:-1]).ravel())
                  for a in (x, truth)]
    return abs(ours - true).mean() / true.mean()


result = restore(EXAMPLES, COMBINE)
ks = 2 ** np.arange(8)
averaged = np.array([(psnr(x), edge_gap(x)) for x in (restore(k, "average") for k in ks)])
draws = np.array([[(psnr(x), edge_gap(x)) for x in (restore(k, "pick one", s) for s in range(10))]
                  for k in ks])
picked = draws.mean(1)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.5, 0.75, 1.9])
images = [("damaged input", damaged), ("first guess", guess),
          (f"restored, k = {EXAMPLES}", result), ("truth", truth)]
for ax, (name, a) in zip(top.subplots(1, 4), images):
    ax.imshow(a, cmap="gray", vmin=0, vmax=1)
    ax.set(title=name, xticks=[], yticks=[])
    ax.grid(False)
spot = cut(truth, *spots).std((1, 2)).argmax()         # the patch with the strongest contrast
here = spots[:, spot:spot + 1]
base = cut(guess, *here)[0]
shown = [("first guess", base)]
shown += [(f"example {j + 1}", base + contrast[spot] * details[nearest[spot, j]]) for j in range(7)]
shown += [("result", cut(result, *here)[0]), ("truth", cut(truth, *here)[0])]
for ax, (name, a) in zip(middle.subplots(1, 10), shown):
    ax.imshow(a, cmap="gray", vmin=0, vmax=1)
    ax.set(xticks=[], yticks=[])
    ax.set_title(name, fontsize=8.5)
    ax.grid(False)
middle.suptitle("one patch: sharp examples that looked the same after the damage", fontsize=11)
ax = bottom.subplots()
for points, name, color in [(averaged, "average of k examples", "C0"), (picked, "one of k at random", "C1")]:
    ax.plot(*points.T, "o-", color=color, label=name)
    for k, p in zip(ks[::2], points[::2]):
        ax.annotate(f"k={k}", p, xytext=(6, 5), textcoords="offset points", fontsize=8)
ax.plot(psnr(guess), edge_gap(guess), "o", color="0.4", ms=9, label="first guess")
ax.set(title="accurate or realistic?", xlabel="PSNR in dB (right = closer to the truth)",
       ylabel="edge statistics differ (low = realistic)", ylim=(0, None))
ax.legend()

print(f"first guess   PSNR {psnr(guess):.1f} dB, edge statistics off by {edge_gap(guess):.0%}")
print(f"restored      PSNR {psnr(result):.1f} dB, edge statistics off by {edge_gap(result):.0%}")
print(f"input not explained (rms)  {np.sqrt(np.mean((damage(result) - damaged)**2)):.4f}")
plt.show()
