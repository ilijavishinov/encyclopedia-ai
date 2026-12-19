"""Optical flow: Lucas-Kanade, Horn-Schunck and coarse-to-fine on two frames with known motion."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb
from scipy.ndimage import map_coordinates, uniform_filter

# --- knobs (same as on the page) ---------------------------------------
SCENE = "zoom"        # two, zoom, turn, stripes
SPEED = 3.0           # pixels per frame
WINDOW = 4            # window radius of Lucas-Kanade
ALPHA = 0.05          # smoothness of Horn-Schunck
NOISE = 0.01
SEED = 2

H, W = 60, 96
rng = np.random.default_rng(SEED)
y, x = np.mgrid[:H, :W] + 0.5


def random_texture(longest):
    """Sum of waves of many sizes, the longer ones stronger, as in natural images."""
    size = 8 * (longest / 8) ** ((np.arange(12) + rng.random(12)) / 12)
    angle, phase = rng.uniform(0, 2 * np.pi, (2, 12))
    kx, ky = 2 * np.pi / size * np.cos(angle), 2 * np.pi / size * np.sin(angle)
    strength = 0.05 * np.sqrt(size / 8)
    return lambda x, y: 0.5 + np.sin(np.multiply.outer(x, kx) + np.multiply.outer(y, ky) + phase) @ strength


textures = [random_texture(n) for n in (70, 50, 50)]


def frame(t, s):
    """Brightness at time t and the true motion (u, v) of every pixel."""
    u, v = np.zeros((H, W)), np.zeros((H, W))
    if SCENE == "zoom":
        f = 1 + s / 40 * t
        X, Y = 48 + (x - 48) / f, 30 + (y - 30) / f
        image, u, v = textures[0](X, Y), (X - 48) * s / 40, (Y - 30) * s / 40
    elif SCENE == "turn":
        a, b = s / 40 * t, s / 40
        X, Y = np.cos(a) * (x - 48) + np.sin(a) * (y - 30), np.cos(a) * (y - 30) - np.sin(a) * (x - 48)
        image = textures[0](X + 48, Y + 30)
        u, v = (np.cos(b) - 1) * X - np.sin(b) * Y, np.sin(b) * X + (np.cos(b) - 1) * Y
    elif SCENE == "stripes":
        image, u = 0.5 + 0.33 * np.sin(0.5 * (x - s * t) + 0.36 * y), u + s
    else:
        image = textures[0](x, y)
        disc = np.hypot(x - 30 - 0.8 * s * t, y - 22 - 0.6 * s * t) < 13
        block = (abs(x - 68 + s * t) < 13) & (abs(y - 38) < 12) & ~disc
        image = np.where(disc, textures[1](x - 0.8 * s * t, y - 0.6 * s * t) - 0.1, image)
        image = np.where(block, textures[2](x + s * t, y) + 0.12, image)
        u, v = np.where(disc, 0.8 * s, np.where(block, -s, 0)), np.where(disc, 0.6 * s, 0)
    return image + rng.normal(0, NOISE, (H, W)), u, v


def derivatives(a, b, u, v):
    """Slopes in space and time after pulling frame b back by the current flow."""
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w] + np.stack([v, u])
    back = map_coordinates(b, [yy, xx], order=1, mode="nearest")
    iy, ix = np.gradient((a + back) / 2)
    seen = (xx >= 0) & (yy >= 0) & (xx <= w - 1) & (yy <= h - 1)   # ignore pixels that left the frame
    return ix * seen, iy * seen, (back - a) * seen


def lucas_kanade(a, b, u=0.0, v=0.0, rounds=1):
    """Least squares for (u, v) in a window around every pixel."""
    u, v = np.zeros_like(a) + u, np.zeros_like(a) + v
    for _ in range(rounds):
        ix, iy, it = derivatives(a, b, u, v)
        xx, xy, yy, xt, yt = [uniform_filter(p, 2 * WINDOW + 1, mode="constant")
                              for p in (ix * ix, ix * iy, iy * iy, ix * it, iy * it)]
        xx, yy = xx + 1e-4, yy + 1e-4                                   # keeps flat windows solvable
        det = xx * yy - xy**2
        du, dv = (xy * yt - yy * xt) / det, (xy * xt - xx * yt) / det
        limit = np.minimum(1, 2 / np.maximum(np.hypot(du, dv), 1e-9))   # at most 2 pixels per round
        u, v = u + limit * du, v + limit * dv
    return u, v


def coarse_to_fine(a, b, levels=3):
    """Solve on a shrunken image first, double the flow, refine."""
    if levels == 1:
        return lucas_kanade(a, b, rounds=3)
    half = lambda p: uniform_filter(p, 3).reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2).mean((1, 3))
    grid = (np.mgrid[:a.shape[0], :a.shape[1]] + 0.5) / 2 - 0.5
    small = coarse_to_fine(half(a), half(b), levels - 1)
    u, v = [2 * map_coordinates(f, grid, order=1, mode="nearest") for f in small]
    return lucas_kanade(a, b, u, v, rounds=3)


def horn_schunck(a, b, rounds=160):
    """The smoothest flow that explains the brightness changes: average the neighbours, then correct."""
    u, v = np.zeros_like(a), np.zeros_like(a)
    ix, iy, it = derivatives(a, b, u, v)
    for _ in range(rounds):
        mu, mv = uniform_filter(u, 3), uniform_filter(v, 3)
        q = (ix * mu + iy * mv + it) / (ALPHA**2 + ix**2 + iy**2)
        u, v = mu - ix * q, mv - iy * q
    return u, v


def endpoint_error(flow, true):
    return np.hypot(flow[0] - true[0], flow[1] - true[1]).mean()


METHODS = {"Lucas-Kanade": lucas_kanade, "Horn-Schunck": horn_schunck, "coarse to fine": coarse_to_fine}
a, *true = frame(0, SPEED)
b = frame(1, SPEED)[0]
flows = {name: method(a, b) for name, method in METHODS.items()}
speeds = [0.5, 1, 2, 3, 4, 6, 8, 10]
curves = []
for s in speeds:
    p, *t = frame(0, s)
    q = frame(1, s)[0]
    curves.append([endpoint_error(m(p, q), t) for m in METHODS.values()] + [np.hypot(*t).mean()])
here = 22, 30         # row, column of one example point
print(f"{'method':<16}{'error (px)':>11}   motion at one point\n{'(truth)':<16}{'':>11}   "
      f"({true[0][here]:.1f}, {true[1][here]:.1f})")
for name, f in flows.items():
    print(f"{name:<16}{endpoint_error(f, true):11.2f}   ({f[0][here]:.1f}, {f[1][here]:.1f})")


def colors(u, v):     # colour = direction, saturation = speed
    top = max(np.hypot(*true).max(), 0.5)
    speed = np.clip(np.hypot(u, v) / top, 0, 1)
    return hsv_to_rgb(np.stack([np.arctan2(v, u) / (2 * np.pi) % 1, speed, np.full((H, W), 0.95)], -1))


fig, axes = plt.subplots(2, 3, figsize=(10, 4.7), layout="constrained")
axes[0, 0].imshow(a, cmap="gray")
step = (slice(4, None, 8), slice(4, None, 8))
axes[0, 0].quiver(x[step] - 0.5, y[step] - 0.5, true[0][step], true[1][step], color="C1", angles="xy")
axes[0, 0].set_title("frame 1 and true motion")
axes[0, 1].imshow(colors(*true))
axes[0, 1].set_title("true motion (colour = direction)")
for ax, (name, f) in zip([axes[0, 2], axes[1, 0], axes[1, 1]], flows.items()):
    ax.imshow(colors(*f))
    ax.set_title(f"{name}: error {endpoint_error(f, true):.2f} px")
for ax in axes.flat[:5]:
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
for c, name in zip(np.transpose(curves), [*METHODS, 'always "no motion"']):
    style = dict(ls="--", color="0.5") if "no" in name else {}
    axes[1, 2].plot(speeds, c, label=name, **style)
axes[1, 2].set(xlabel="speed (pixels per frame)", ylabel="error (px)", ylim=(0, 1.1 * c.max()))
axes[1, 2].legend(fontsize=8)
plt.show()
