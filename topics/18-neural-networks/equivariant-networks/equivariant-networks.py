"""Equivariant networks: share each filter over quarter turns (p4) and mirror images (p4m).

Three small networks with the same number of weights learn five shapes from
upright images. Only the one with quarter turns built in also recognises
turned shapes, and the one with mirror images built in cannot tell L from J.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING = "upright"     # orientation of the training images: "upright", "quarter", "any"
SHAPE = "L"              # shape in the probability plot: L, J, S, Z or T
FILTER = 1               # filter whose maps are shown, 1 to 8
STEPS = 120
SEED = 1

SIZE, KERNEL, FILTERS, BATCH, LEARNING_RATE = 13, 7, 8, 16, 0.03
GROUPS = {"none": "ordinary CNN", "p4": "p4: quarter turns", "p4m": "p4m: turns and mirrors"}
SEGMENTS = {                                        # line segments (x1, y1, x2, y2)
    "L": [(-1, -2, -1, 2), (-1, 2, 1, 2)], "J": [(1, -2, 1, 2), (1, 2, -1, 2)],
    "S": [(2, -1, 0, -1), (0, -1, 0, 1), (0, 1, -2, 1)], "Z": [(-2, -1, 0, -1), (0, -1, 0, 1), (0, 1, 2, 1)],
    "T": [(-2, -1.5, 2, -1.5), (0, -1.5, 0, 2)]}
NAMES = list(SEGMENTS)
rng = np.random.default_rng(SEED)


def draw_shape(name, degrees, shift=(0.4, -0.3), noise=0.0):
    """Draw the shape, shifted and then turned clockwise, on a SIZE x SIZE pixel grid."""
    row, col = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    x, y = c * col + s * row - shift[0], -s * col + c * row - shift[1]      # back to the upright shape
    distance = np.full((SIZE, SIZE), 9.0)
    for x1, y1, x2, y2 in SEGMENTS[name]:
        ux, uy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * ux + (y - y1) * uy) / (ux**2 + uy**2), 0, 1)
        distance = np.minimum(distance, np.hypot(x - x1 - t * ux, y - y1 - t * uy))
    return np.clip(1.1 - distance, 0, 1) + rng.normal(0, noise, (SIZE, SIZE))


def make_images(orientation, n):
    y = np.arange(n) % 5
    turn = {"upright": np.zeros(n), "quarter": 90 * rng.integers(4, size=n),
            "any": rng.uniform(0, 360, n)}[orientation]
    return np.array([draw_shape(NAMES[k], a, rng.normal(0, 0.7, 2), 0.1) for k, a in zip(y, turn)]), y


def copies(group):
    """For each group element: which weight of the filter sits at which pixel."""
    index = np.arange(KERNEL**2).reshape(KERNEL, KERNEL)
    turns = [np.rot90(index, -k) for k in range(4)]
    mirrored = [np.rot90(index[:, ::-1], -k) for k in range(4)]
    return np.array({"none": turns[:1], "p4": turns, "p4m": turns + mirrored}[group]).reshape(-1, KERNEL**2)


def responses(net, images):
    """Slide every transformed copy of every filter over the images: (image, filter, copy, position)."""
    patches = np.lib.stride_tricks.sliding_window_view(images, (KERNEL, KERNEL), axis=(1, 2))
    patches = patches.reshape(len(images), -1, KERNEL**2)
    bank = net["filters"][:, net["copies"]].reshape(-1, KERNEL**2)
    maps = (patches @ bank.T).transpose(0, 2, 1)
    return maps.reshape(len(images), FILTERS, len(net["copies"]), -1), patches


def forward(net, images):
    maps, patches = responses(net, images)
    flat = maps.reshape(len(images), FILTERS, -1)
    best = flat.argmax(2)                           # maximum over positions AND group elements: invariant
    features = np.take_along_axis(flat, best[..., None], 2)[..., 0]
    z = features @ net["out"] + net["bias"]
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True), features, best, patches


def train(group, x, y):
    net = {"filters": rng.normal(0, 0.05, (FILTERS, KERNEL**2)), "out": rng.normal(0, 0.3, (FILTERS, 5)),
           "bias": np.zeros(5), "copies": copies(group)}
    keys = ["filters", "out", "bias"]
    m, v = {k: np.zeros_like(net[k]) for k in keys}, {k: np.zeros_like(net[k]) for k in keys}
    for step in range(1, STEPS + 1):
        pick = rng.integers(len(x), size=BATCH)
        p, features, best, patches = forward(net, x[pick])
        error = (p - np.eye(5)[y[pick]]) / BATCH
        grad = {"out": features.T @ error, "bias": error.sum(0), "filters": np.zeros_like(net["filters"])}
        back, (copy, position) = error @ net["out"].T, np.divmod(best, patches.shape[1])
        for f in range(FILTERS):                    # send each gradient back to the shared weights
            seen = patches[np.arange(BATCH), position[:, f]] * back[:, f, None]
            np.add.at(grad["filters"][f], net["copies"][copy[:, f]], seen)
        for k in keys:                              # Adam
            m[k] += 0.1 * (grad[k] - m[k])
            v[k] += 0.001 * (grad[k]**2 - v[k])
            net[k] -= LEARNING_RATE * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
    return net


x, y = make_images(TRAINING, 200)
nets = {g: train(g, x, y) for g in GROUPS}
tests = {kind: make_images(kind, 500) for kind in ("upright", "quarter", "any")}
accuracy = {g: [(forward(nets[g], a)[0].argmax(1) == b).mean() for a, b in tests.values()] for g in GROUPS}
angles = np.arange(0, 361, 5)
turned = np.array([draw_shape(SHAPE, a) for a in angles])
side = SIZE - KERNEL + 1
maps = responses(nets["p4"], turned[[0, 18]])[0][:, FILTER - 1].reshape(2, 4, side, side)   # 0 and 90 degrees
error = np.abs(np.rot90(maps[0], -1, axes=(1, 2)) - np.roll(maps[1], -1, axis=0)).max()

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 9.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
axes = top.subplots(2, 5)
for i in range(2):
    axes[i, 0].imshow(turned[18 * i], cmap="gray_r")
    axes[i, 0].set_title(f"input, {90 * i}°")
    for k in range(4):
        axes[i, k + 1].imshow(maps[i, k], cmap="RdBu_r", vmin=-np.abs(maps).max(), vmax=np.abs(maps).max())
        axes[i, k + 1].set_title(f"copy {90 * k}°: max {maps[i, k].max():.2f}", fontsize=10)
for a in axes.flat:
    a.set(xticks=[], yticks=[])
    a.grid(False)
top.suptitle(f"p4 network, filter {FILTER}: turn the input and the maps turn and move one place")
left, right = bottom.subplots(2, 1)
for i, (g, color) in enumerate(zip(GROUPS, ("C1", "C0", "C4"))):
    left.plot(angles, forward(nets[g], turned)[0][:, NAMES.index(SHAPE)], color=color, lw=2, label=GROUPS[g])
    bars = right.bar(np.arange(3) + 0.27 * (i - 1), accuracy[g], 0.26, color=color)
    right.bar_label(bars, fmt="{:.0%}")
left.set(title=f"probability given to the right answer ({SHAPE})", xlabel="rotation (degrees)")
left.set_xticks(range(0, 361, 90))
left.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.0), framealpha=0.9)
left.set_ylim(0, 1.25)
right.set(title=f"accuracy on new images (trained on: {TRAINING})", ylim=(0, 1.15))
right.set_xticks(range(3), ["upright", "quarter turns", "any angle"])

print("accuracy            upright  quarter turns  any angle")
for g, a in accuracy.items():
    print(f"{GROUPS[g]:23s} {a[0]:4.0%} {a[1]:10.0%} {a[2]:12.0%}")
print(f"equivariance error  {error:.1e}  (largest difference after turning the p4 maps by hand)")
plt.show()
