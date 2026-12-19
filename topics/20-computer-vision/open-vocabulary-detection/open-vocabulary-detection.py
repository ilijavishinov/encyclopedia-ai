"""Open-vocabulary detection: name boxes by comparing them with words.

Coloured shapes are described by measured colour and outline. A linear map learns to translate these features
into the space of word vectors, from a few categories, and is then asked for combinations it has never seen.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

# --- knobs (same as on the page) ---------------------------------------
PROMPT = "red star . blue circle . green triangle"
THRESHOLD = 0.70       # smallest similarity that counts as found
CATEGORIES = 16        # number of training categories, 4 to 16
SEED = 1
SCENE = 10             # another scene

WIDTH, HEIGHT, DIM, UNITS, MIXED = 150, 84, 48, 60, 20
COLORS = {"red": (.86, .2, .2), "green": (.2, .66, .32), "blue": (.2, .36, .86), "yellow": (.94, .8, .2),
          "purple": (.58, .28, .72)}
SHAPES = ["circle", "square", "triangle", "star"]
SYNONYMS = {"crimson": "red", "emerald": "green", "azure": "blue", "golden": "yellow", "violet": "purple",
            "disc": "circle", "ball": "circle", "box": "square", "pyramid": "triangle", "starfish": "star"}
BASE = ("red circle,blue square,green triangle,yellow star,purple circle,red square,blue triangle,green star,"
        "yellow circle,purple square,red triangle,blue star,green circle,yellow square,purple triangle,"
        "purple star").split(",")
NOVEL = ["red star", "blue circle", "green square", "yellow triangle"]      # never used for training
rng = np.random.default_rng(SEED)


def outline(shape, angle):
    """Radius of the shape in each direction (longest = 1)."""
    if shape in ("circle", "ring"):
        return np.full_like(angle, 0.9)
    corners = {"square": 4, "triangle": 3, "star": 10}[shape]
    sector = 2 * np.pi / corners
    a = angle % sector
    r0, r1 = np.ones_like(a), np.ones_like(a)
    if shape == "star":                                  # corners alternate between 1 and 0.45
        odd = (angle // sector % 2).astype(int)
        r0, r1 = np.choose(odd, [1, .45]), np.choose(odd, [.45, 1])
    return r0 * r1 * np.sin(sector) / (r0 * np.sin(a) + r1 * np.sin(sector - a))


def draw(image, name, x, y, rng):
    color, shape = name.split()
    r, turn = rng.uniform(8, 12.5), rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
    distance, angle = np.hypot(xx - x, yy - y) / r, (np.arctan2(yy - y, xx - x) + turn) % (2 * np.pi)
    inside = (distance < outline(shape, angle)) & ((shape != "ring") | (distance > 0.5))
    paint = np.array(COLORS[color]) * rng.uniform(0.75, 1.1) + rng.normal(0, 0.04, (inside.sum(), 3))
    image[inside] = np.clip(paint, 0, 1)


def paper(h, w, rng):
    return np.repeat(0.86 + 0.02 * rng.normal(size=(h, w, 1)), 3, 2)


def boxes_and_features(image):
    """Every region that is not grey is a box. Measure its colour and outline."""
    regions, count = ndimage.label(np.ptp(image, axis=2) > 0.16)
    boxes, features = [], []
    for i in range(1, count + 1):
        y, x = np.nonzero(regions == i)
        if len(x) < 30:
            continue
        color, dx, dy = image[y, x].mean(0), x - x.mean(), y - y.mean()
        distance = np.hypot(dx, dy)
        big = distance.max()
        sector = ((np.arctan2(dy, dx) / (2 * np.pi)) % 1 * 24).astype(int) % 24
        radius = np.array([distance[sector == s].max(initial=0) for s in range(24)])
        waves = abs(np.fft.rfft(radius))[3:6] / radius.sum() * 5                  # 3, 4 or 5 corners?
        middle = (distance < 0.4 * big).sum() / (np.pi * 0.16 * big**2)           # a hole?
        features.append([*color / color.mean(), len(x) / (np.pi * big**2), *waves, middle])
        boxes.append((x.min(), y.min(), x.max() + 1, y.max() + 1))
    return np.array(boxes), np.array(features)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


vectors = {w: unit(rng.normal(size=DIM)) for w in [*COLORS, *SHAPES, "black"]}    # toy text encoder
vectors["ring"] = unit(0.45 * vectors["circle"] + 0.9 * unit(rng.normal(size=DIM)))
for word, meaning in SYNONYMS.items():
    vectors[word] = unit(0.9 * vectors[meaning] + 0.44 * unit(rng.normal(size=DIM)))


def embed(phrase):
    return unit(np.sum([vectors[w] for w in phrase.split() if w in vectors], axis=0))


def examples(names, n):
    out = []
    for name in np.repeat(names, n):
        image = paper(32, 32, rng)
        draw(image, name, *rng.uniform(15, 17, 2), rng)
        out.append(boxes_and_features(image)[1][0])
    return np.array(out).reshape(len(names), n, -1)


train, test = examples(BASE, 24), examples(BASE + NOVEL, 12)
mean, spread = train.mean((0, 1)), np.maximum(train.std((0, 1)), 0.05)
mask = np.ones((UNITS, 8))                               # 20 units see everything, 20 colour, 20 outline
mask[MIXED::2, 3:], mask[MIXED + 1::2, :3] = 0, 0
weights, offsets = rng.normal(size=(UNITS, 8)) * mask, rng.normal(size=UNITS)


def backbone(x):
    z = (x - mean) / spread
    return np.concatenate([np.ones((*z.shape[:-1], 1)), z, np.tanh(0.7 * z @ weights.T + offsets)], -1)


def translate(n):
    """Least squares from features to the word vectors of the first n training categories."""
    F = backbone(train[:n]).reshape(-1, UNITS + 9)
    T = np.repeat([embed(name) for name in BASE[:n]], train.shape[1], 0)
    return np.linalg.solve(F.T @ F + np.eye(F.shape[1]), F.T @ T)


def right_names(n):
    names = BASE[:n] + NOVEL
    guess = (backbone(test) @ translate(n) @ np.array([embed(p) for p in names]).T).argmax(-1)
    truth = np.array([names.index(p) if p in names else -1 for p in BASE + NOVEL])[:, None]
    return (guess == truth)[:n].mean(), (guess == truth)[16:].mean()


sizes = np.arange(4, 17)
base_curve, novel_curve = np.transpose([right_names(n) for n in sizes])
scene_rng = np.random.default_rng(SCENE)
scene = paper(HEIGHT, WIDTH, scene_rng)
inside = ["red star", "blue circle", "green triangle", *scene_rng.choice(BASE, 4),
          "red ring"]                                    # a shape it has never learned
for name, spot in zip(inside, scene_rng.permutation(10)):
    draw(scene, name, 15 + 30 * (spot % 5), 23 + 38 * (spot // 5), scene_rng)
boxes, measured = boxes_and_features(scene)
phrases = [p.strip() for p in PROMPT.split(".") if p.strip()]
similarity = unit(backbone(measured) @ translate(CATEGORIES)) @ np.array([embed(p) for p in phrases]).T
best = similarity.argmax(1)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.5, 1])
ax = top.subplots()
ax.imshow(scene)
ax.set(title=f'prompt: "{PROMPT}"', xticks=[], yticks=[])
ax.grid(False)
for i, (x0, y0, x1, y1) in enumerate(boxes):
    found = similarity[i, best[i]] >= THRESHOLD
    color = f"C{best[i]}" if found else "0.4"
    ax.add_patch(plt.Rectangle((x0 - 1.5, y0 - 1.5), x1 - x0 + 2, y1 - y0 + 2, fill=False, ec=color,
                               lw=2 if found else 1, ls="-" if found else "--"))
    label = f"{phrases[best[i]]} {similarity[i, best[i]]:.2f}" if found else ""
    ax.text((x0 + x1) / 2, y0 - 2.5, f"{i + 1}  {label}", ha="center", va="bottom", color="black", fontsize=9)
left, right = bottom.subplots(1, 2, width_ratios=[1, 1.3])
left.imshow(similarity, vmin=0, vmax=1, cmap="Blues", aspect="auto")
for (i, j), s in np.ndenumerate(similarity):
    left.text(j, i, f"{s:.2f}", ha="center", va="center", color="white" if s > 0.6 else "black", fontsize=8)
left.set(title="similarity of boxes and phrases", ylabel="box", xticks=range(len(phrases)),
         yticks=range(len(boxes)), yticklabels=range(1, len(boxes) + 1))
left.set_xticklabels([p.replace(" ", "\n") for p in phrases])
left.grid(False)
right.plot(sizes, base_curve, "o-", label="trained categories")
right.plot(sizes, novel_curve, "o-", label="four combinations never trained")
right.axvline(CATEGORIES, color="0.4", ls=":")
right.set(title="boxes that get the right name", xlabel="number of training categories", ylim=(0, 1.05))
right.legend(loc="lower right")

for i, row in enumerate(similarity):
    verdict = "found" if row.max() >= THRESHOLD else "-"
    print(f"box {i + 1}: {phrases[best[i]]:18s} {row.max():5.2f}  {verdict}")
k = CATEGORIES - 4
print(f"right names with {CATEGORIES} training categories: "
      f"{base_curve[k]:.0%} trained, {novel_curve[k]:.0%} new")
plt.show()
