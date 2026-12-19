"""Image classification pipeline: from pixels to a label.

Draws small photos of four kinds of things, trains a network with and without
augmentation, then deploys it with a correct and several broken preprocessing steps.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N_TRAIN = 200        # training photos, 20 to 400
AUGMENT = "geo"      # none, geo (random shift + flip), all (also brightness)
HIDDEN = 24          # hidden units; 0 = linear network
DEPLOY = "bgr"       # ok, bgr, no mean, raw, squash  (shown in the confusion matrix)
EPOCHS = 40
SEED = 1

NAMES = ["tomato", "red bus", "blueberry", "blue bus"]  # class = shape + 2 * colour
H, W, S = 32, 44, 16                                    # photo size, network input size


def photo(label, rng):
    """One 32 x 44 RGB photo: a disc or a long box, red or blue, anywhere near the centre."""
    cx, cy = W / 2 + rng.uniform(-7, 7), H / 2 + rng.uniform(-4.5, 4.5)
    r, light = rng.uniform(5.5, 9.5), rng.uniform(0.55, 1.25)
    y, x = np.mgrid[:H, :W]
    if label % 2:
        inside = (abs(x - cx) < 1.4 * r) & (abs(y - cy) < 0.56 * r)
    else:
        inside = (x - cx) ** 2 + (y - cy) ** 2 < r**2
    colour = np.array([70, 95, 190] if label >= 2 else [195, 75, 60]) + rng.normal(0, 22, 3)
    ground = rng.uniform(90, 180) + rng.uniform(-35, 35) * (x / W - 0.5)
    clean = np.where(inside[..., None], colour, ground[..., None])
    return np.clip(np.round(light * clean + rng.normal(0, 16, (H, W, 3))), 0, 255)


def shrink(img):
    """Average 2 x 2 blocks and scale 0..255 to 0..1."""
    return img.reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3)) / 255


def crop(small, dx=3, dy=0, flip=False, gain=1.0):
    """A 16 x 16 window of the shrunken photo; edge pixels are repeated outside."""
    rows = np.clip(np.arange(S) + dy, 0, S - 1)
    cols = np.clip(np.arange(S) + dx, 0, W // 2 - 1)
    out = small[np.ix_(rows, cols)]
    return np.minimum(1, gain * (out[:, ::-1] if flip else out))


def augment(small, kind, rng):
    if kind == "none":
        return crop(small)
    gain = rng.uniform(0.7, 1.3) if kind == "all" else 1.0
    return crop(small, rng.integers(0, 7), rng.integers(-2, 3), rng.random() < 0.5, gain)


def preprocess(img, how, mean, std):
    """What the network receives if the deployed code works like `how`."""
    if how == "squash":   # squeeze the whole width into 16 columns instead of cropping
        rows = img.reshape(H // 2, 2, W, 3).mean(1) / 255
        edges = np.arange(S + 1) * W / S
        x = np.stack([rows[:, int(a):int(np.ceil(b))].mean(1) for a, b in zip(edges, edges[1:])], 1)
    else:
        x = crop(shrink(img))
    if how == "bgr":
        x = x[..., ::-1]
    if how == "raw":
        return x
    return x / std if how == "no mean" else (x - mean) / std


def train(kind, small, y, mean, std, test, y_test, rng):
    """Momentum SGD on cross-entropy; one fresh random edit per photo and pass."""
    d = S * S * 3
    W1, b1 = rng.normal(0, np.sqrt(1 / d), (d, HIDDEN)), np.zeros(HIDDEN)
    W2, b2 = rng.normal(0, 0.1 if HIDDEN else 0.001, (HIDDEN or d, 4)), np.zeros(4)
    v1, v2, curve = np.zeros_like(W1), np.zeros_like(W2), []

    def forward(x):
        f = np.maximum(0, x @ W1 + b1) if HIDDEN else x
        z = f @ W2 + b2
        p = np.exp(z - z.max(1, keepdims=True))
        return f, p / p.sum(1, keepdims=True)

    for epoch in range(EPOCHS):
        rate = (0.008 if HIDDEN else 0.002) * (1 - epoch / EPOCHS)
        for batch in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / 16))):
            x = np.array([(augment(small[i], kind, rng) - mean) / std for i in batch]).reshape(len(batch), -1)
            f, p = forward(x)
            error = (p - np.eye(4)[y[batch]]) / len(batch)      # d loss / d score
            if HIDDEN:
                back = (error @ W2.T) * (f > 0)
                v1 = 0.9 * v1 - rate * x.T @ back
                b1 -= rate * back.sum(0)
            v2 = 0.9 * v2 - rate * f.T @ error
            b2 -= rate * error.sum(0)
            W1 += v1
            W2 += v2
        curve.append(np.mean(forward(test)[1].argmax(1) == y_test))
    return forward, curve


# --- data and training ---------------------------------------------------
rng = np.random.default_rng(SEED)
y, y_test = np.arange(N_TRAIN) % 4, np.arange(240) % 4
photos, photos_test = [photo(k, rng) for k in y], [photo(k, rng) for k in y_test]
small = np.array([shrink(p) for p in photos])
mean, std = small.mean((0, 1, 2)), small.std((0, 1, 2))
inputs = {how: np.array([preprocess(p, how, mean, std) for p in photos_test]).reshape(240, -1)
          for how in ["ok", "no mean", "raw", "squash", "bgr"]}
kinds = ["none"] + ([AUGMENT] if AUGMENT != "none" else [])
runs = {k: train(k, small, y, mean, std, inputs["ok"], y_test, np.random.default_rng(SEED + 10))
        for k in kinds}
forward = runs[AUGMENT][0]
guess = {how: forward(x)[1].argmax(1) for how, x in inputs.items()}

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.5])
show = lambda x: np.clip(0.5 + 0.22 * x.reshape(S, S, 3), 0, 1)  # normalised values as colours
example = 1                                                      # a red bus
steps = [("1 photo", photos_test[example] / 255), ("2 shrunk + cropped", crop(shrink(photos_test[example]))),
         ("3 normalised", show(inputs["ok"][example])),
         (f'deployed: "{DEPLOY}"', show(inputs[DEPLOY][example])),
         (f"augmented ({AUGMENT})", augment(small[1], AUGMENT, rng)),
         ("augmented again", augment(small[1], AUGMENT, rng))]
for a, (title, image) in zip(top.subplots(1, 6), steps):
    a.imshow(image)
    a.set(title=title, xticks=[], yticks=[])
    a.title.set_fontsize(9)
left, right = bottom.subplots(1, 2)
for k, (_, curve) in runs.items():
    left.plot(range(1, EPOCHS + 1), curve, label=f"augmentation: {k}")
left.set(title="accuracy on new photos", xlabel="pass over the data (epoch)", ylim=(0.2, 1.02))
left.legend(loc="lower right")
table = np.zeros((4, 4), int)
np.add.at(table, (y_test, guess[DEPLOY]), 1)
right.imshow(table, vmin=0, vmax=80)
right.grid(False)
for (i, j), v in np.ndenumerate(table):
    right.text(j, i, v, ha="center", va="center", color="w" if v > 45 else "k")
right.set(title=f'confusion matrix, deployed: "{DEPLOY}"', xlabel="predicted", ylabel="true",
          xticks=range(4), xticklabels=NAMES, yticks=range(4), yticklabels=NAMES)

train_x = np.array([(crop(s) - mean) / std for s in small]).reshape(N_TRAIN, -1)
print(f"training accuracy ({AUGMENT})      {np.mean(forward(train_x)[1].argmax(1) == y):.1%}")
for k, (_, curve) in runs.items():
    print(f"new photos, augmentation {k:<5} {curve[-1]:.1%}")
for how, g in guess.items():
    print(f'deployed with "{how}"'.ljust(31) + f"{np.mean(g == y_test):.1%}")
plt.show()
