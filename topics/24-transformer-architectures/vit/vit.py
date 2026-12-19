"""Vision transformer (ViT): an image as a sequence of patches.

Cuts a synthetic picture into patches, turns them into tokens, and draws how
much one patch attends to all others in a hand-built attention head.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
PATCH = 12               # patch size in pixels: 6, 8, 12, 16, 24, 32
TEMPERATURE = 0.08       # attention temperature: small = only the most similar patches count
POSITION_WEIGHT = 0.3    # 0 = colour only, 3 = almost only the nearest patches
SCENE = "house"          # house (two suns and a house) or board (checkerboard and a disc)
SELECTED = None          # (row, column) of the patch that looks around; None = same default as the page
SIZE, WIDTH = 96, 768    # image size in pixels, token width D of ViT-Base


def make_image():
    y, x = np.indices((SIZE, SIZE))
    image = np.empty((SIZE, SIZE, 3))
    if SCENE == "board":
        odd = (x // 24 + y // 24) % 2 == 1
        image[:] = np.where(odd[..., None], [40, 40, 60], [220, 220, 230])
        image[np.hypot(x - 60, y - 40) < 18] = [230, 120, 40]
        return image / 255
    image[:] = [120, 170, 230]                                                       # sky
    image[(y > 30) & (y <= 48) & (abs(x - 51) < (y - 30) * 0.95)] = [110, 60, 50]    # roof
    image[(x > 36) & (x < 66) & (y > 48)] = [200, 80, 70]                            # wall
    image[y > 70] = [80, 160, 80]                                                    # grass
    image[(np.hypot(x - 18, y - 16) < 10) | (np.hypot(x - 80, y - 20) < 9)] = [250, 200, 60]   # suns
    return image / 255


def patchify(image, p):
    """(H, W, 3) -> (N, p*p*3): one flattened row of numbers per patch, in reading order."""
    g = SIZE // p
    blocks = image[:g * p, :g * p].reshape(g, p, g, p, 3)      # rows, y inside, columns, x inside, colour
    return blocks.transpose(0, 2, 1, 3, 4).reshape(g * g, p * p * 3)


def attention_from(i, colors, grid_positions):
    """Softmax over -(colour distance + weight * position distance) / temperature.

    Hand-built, so that it can be interpreted; a trained ViT learns such scores as q·k."""
    color_distance = np.linalg.norm(colors - colors[i], axis=1) / np.sqrt(3)
    position_distance = np.linalg.norm(grid_positions - grid_positions[i], axis=1) / (SIZE // PATCH)
    scores = -(color_distance + POSITION_WEIGHT * position_distance) / TEMPERATURE
    w = np.exp(scores - scores.max())
    return w / w.sum()


# --- compute ------------------------------------------------------------
image = make_image()
patches = patchify(image, PATCH)
g = SIZE // PATCH
n = len(patches)

# the sequence that enters the transformer: z0 = [class token; patches · E] + position embeddings
rng = np.random.default_rng(0)                                 # random here, learned in a real ViT
E, class_token = rng.normal(0, 0.02, (PATCH * PATCH * 3, WIDTH)), rng.normal(0, 0.02, (1, WIDTH))
z0 = np.r_[class_token, patches @ E] + rng.normal(0, 0.02, (n + 1, WIDTH))

colors = patches.reshape(n, -1, 3).mean(axis=1)
positions = np.array([divmod(i, g) for i in range(n)])         # (row, column) of every patch
row, col = SELECTED or (int(g * 0.6), int(g * 0.5))
selected = row * g + col
weights = attention_from(selected, colors, positions)
effective = np.exp(-np.sum(weights * np.log(np.maximum(weights, 1e-300))))
relative_cost = (n / (SIZE // 16) ** 2) ** 2                   # attention cost grows with N squared

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["image", "attention"], ["tokens", "tokens"], ["share", "share"]],
                             figsize=(9, 7.8), height_ratios=[4, 0.5, 1.4], layout="constrained")
brightness = np.sqrt(weights / weights.max()).reshape(g, g)    # sqrt makes small weights visible
shade = np.kron(0.28 + 0.72 * brightness, np.ones((PATCH, PATCH)))
ax["image"].imshow(image)
ax["image"].set_title(f"image cut into {g} × {g} patches of {PATCH} × {PATCH} pixels")
ax["attention"].imshow(image[:g * PATCH, :g * PATCH] * shade[..., None])
ax["attention"].set_title("attention of the framed patch (bright = more)")
for key in ("image", "attention"):
    for k in range(1, g):
        ax[key].axhline(k * PATCH - 0.5, color="white", lw=0.6)
        ax[key].axvline(k * PATCH - 0.5, color="white", lw=0.6)
    corner = (col * PATCH - 0.5, row * PATCH - 0.5)
    ax[key].add_patch(Rectangle(corner, PATCH, PATCH, fill=False, ec="gold", lw=3))
    ax[key].axis("off")
ax["tokens"].imshow(np.r_[[[0, 0, 0]], colors][None], aspect="auto", interpolation="nearest")
ax["tokens"].set_title(f"what the transformer sees: class token (black) + {n} patch tokens (mean colour)")
ax["tokens"].set(yticks=[], xticks=[])
ax["share"].bar(np.arange(1, n + 1), weights, 1, color="C0")
ax["share"].set(title=f"attention weight per token: about {effective:.0f} patches share the attention",
                xlabel="token (0 = class token)", ylabel="weight", xlim=(-0.5, n + 0.5))
ax["tokens"].grid(False)

print(f"patches N               {g} x {g} = {n}")
print(f"numbers per patch       {patches.shape[1]}  (P² · 3)")
print(f"sequence z0             {z0.shape[0]} tokens x {z0.shape[1]}")
print(f"attention entries N²    {n * n:,}")
print(f"cost relative to P = 16 {relative_cost:.2f}x")
print(f"effective patches       {effective:.1f}  (e^entropy)")
plt.show()
