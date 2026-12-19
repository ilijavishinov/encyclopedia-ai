"""Depth from a stereo pair: matching windows and semi-global matching.

Draws a small scene as seen by two cameras side by side, finds for every left pixel how far it
jumps in the right image, and turns the jump (disparity) into depth.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WINDOW = 5                # matching window in pixels, odd, 1 to 21
METHOD = "lowest cost"    # lowest cost, semi-global
BASELINE = 12             # distance between the cameras in cm, 2 to 22
NOISE = 0.04              # camera noise, 0 to 0.2
PIXEL = (44, 60)          # column, row of the pixel whose cost curve is shown; (80, 25) is on the blank panel
SEED = 8

W, H, FOCAL = 160, 100, 120       # image size and focal length in pixels
MAX_D = 30                        # disparities searched: 0 to 29
SMALL_STEP, BIG_STEP = 0.05, 0.2  # smoothness penalties P1, P2 of semi-global matching
rng = np.random.default_rng(SEED)
grid = rng.random((6, 140, 400))  # random brightness values, one sheet per surface


def texture(k, x, y, size):
    """Smooth random pattern: bilinear interpolation between random values."""
    u, v = x / size + 60, y / size + 10
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b, g = u - i, v - j, grid[k]
    return (g[j, i] * (1 - a) + g[j, i + 1] * a) * (1 - b) + (g[j + 1, i] * (1 - a) + g[j + 1, i + 1] * a) * b


# surfaces from front to back: depth in metres, where they are in the left image, brightness
SCENE = [
    ("pole", lambda y: 0.95 + 0 * y, lambda x, y: (x >= 128) & (x < 133) & (y > 8) & (y < 92),
     lambda x, y: 0.15 + 0.35 * texture(0, x, y, 1.6)),
    ("disc", lambda y: 1.2 + 0 * y, lambda x, y: (x - 44)**2 + (y - 64)**2 < 17**2,
     lambda x, y: 0.35 + 0.6 * texture(1, x, y, 2.0)),
    ("box", lambda y: 1.8 + 0 * y, lambda x, y: (x >= 76) & (x < 114) & (y >= 44) & (y < 80),
     lambda x, y: 0.1 + 0.6 * texture(2, x, y, 2.2)),
    ("blank panel", lambda y: 2.6 + 0 * y, lambda x, y: (x >= 58) & (x < 98) & (y >= 10) & (y < 38),
     lambda x, y: 0.8 + 0 * x),
    ("floor", lambda y: 4 / (1 + 3 * np.maximum(y - 70, 0) / 30), lambda x, y: y >= 70,
     lambda x, y: 0.25 + 0.5 * texture(3, x, y, 2.4)),
    ("wall", lambda y: 4 + 0 * y, lambda x, y: np.ones(x.shape, bool),
     lambda x, y: 0.2 + 0.7 * texture(4, x, y, 2.2)),
]
focal_times_base = FOCAL * BASELINE / 100      # Z = f B / d


def view(x_image, y, camera):
    """Brightness, disparity and surface number seen at each position of the left (0) or right (1) image."""
    brightness, disparity, surface = np.zeros(y.shape), np.zeros(y.shape), np.full(y.shape, -1)
    for k, (_, depth, inside, shade) in enumerate(SCENE):
        d = focal_times_base / depth(y)
        x = x_image + camera * d               # where this surface point is in the left image
        hit = (surface < 0) & inside(x, y)     # the first surface that is hit hides the others
        brightness[hit], disparity[hit], surface[hit] = shade(x, y)[hit], d[hit], k
    return brightness, disparity, surface


xs, ys = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
left, truth, surface = view(xs, ys, 0)
right = view(xs, ys, 1)[0]
left, right = left + NOISE * rng.normal(size=left.shape), right + NOISE * rng.normal(size=left.shape)
# hidden: outside the right image, or covered there by something nearer
hidden = (xs - truth < 0) | (view(xs - truth, ys, 1)[2] != surface)


def window_mean(a):
    """Mean over the window around each pixel, with running sums (fast for any window)."""
    r = WINDOW // 2
    total = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0, y1 = np.maximum(np.arange(H) - r, 0), np.minimum(np.arange(H) + r + 1, H)
    x0, x1 = np.maximum(np.arange(W) - r, 0), np.minimum(np.arange(W) + r + 1, W)
    s = total[np.ix_(y1, x1)] - total[np.ix_(y0, x1)] - total[np.ix_(y1, x0)] + total[np.ix_(y0, x0)]
    return s / np.outer(y1 - y0, x1 - x0)


def matching_cost():
    """cost[y, x, d]: how different are left pixel x and right pixel x - d?"""
    cost = np.empty((H, W, MAX_D))
    for d in range(MAX_D):
        difference = np.full((H, W), 0.35)     # no partner: outside the right image
        difference[:, d:] = abs(left[:, d:] - right[:, :W - d])
        cost[..., d] = window_mean(difference)
    return cost


def smooth_along(cost):
    """One sweep of semi-global matching, from the first to the last entry of axis 0."""
    out = cost.copy()
    for i in range(1, len(cost)):
        before = out[i - 1]
        lowest = before.min(-1, keepdims=True)
        one_less = np.pad(before, ((0, 0), (1, 0)), constant_values=np.inf)[:, :-1]
        one_more = np.pad(before, ((0, 0), (0, 1)), constant_values=np.inf)[:, 1:]
        best = np.min([before, one_less + SMALL_STEP, one_more + SMALL_STEP,
                       np.broadcast_to(lowest + BIG_STEP, before.shape)], axis=0)
        out[i] += best - lowest
    return out


cost = matching_cost()
if METHOD == "semi-global":                    # down, up, right, left; then average
    turned = cost.transpose(1, 0, 2)
    cost = (smooth_along(cost) + smooth_along(cost[::-1])[::-1]
            + (smooth_along(turned) + smooth_along(turned[::-1])[::-1]).transpose(1, 0, 2)) / 4

# lowest cost, refined between whole pixels by a parabola through three costs
best = cost.argmin(-1)
k = np.clip(best, 1, MAX_D - 2)[..., None]
a, b, c = (np.take_along_axis(cost, k + o, -1)[..., 0] for o in (-1, 0, 1))
curved = (best == k[..., 0]) & (a - 2 * b + c > 1e-9)
disparity = best + np.where(curved, (a - c) / (2 * np.where(curved, a - 2 * b + c, 1)), 0)
wrong = abs(disparity - truth) > 1
panel = surface == 3

# --- draw ---------------------------------------------------------------
px, py = PIXEL
fig, ax = plt.subplot_mosaic([["left", "right"], ["disparity", "errors"], ["cost", "cost"]], figsize=(9, 8),
                             height_ratios=[1.5, 1.5, 1], layout="constrained")
for key, image in [("left", left), ("right", right)]:
    ax[key].imshow(image, cmap="gray", vmin=0, vmax=1)
    ax[key].set_title(f"{key} image")
ax["left"].plot(px, py, "s", ms=WINDOW + 5, mfc="none", mec="C0", mew=2)
ax["right"].axhline(py, color="C1", ls="--", lw=1)
ax["right"].plot(px - disparity[py, px], py, "s", ms=WINDOW + 5, mfc="none", mec="C0", mew=2)
ax["disparity"].imshow(disparity, vmin=0, vmax=max(8, focal_times_base / 0.9))
ax["disparity"].set_title(f"computed disparity ({METHOD}), dark = near")
picture = np.full((H, W, 3), 0.93)
picture[wrong], picture[hidden] = (0.93, 0.28, 0.28), (0.4, 0.4, 0.4)
ax["errors"].imshow(picture)
ax["errors"].set_title("red: off by > 1 px, grey: hidden from the right")
for key in ("left", "right", "disparity", "errors"):
    ax[key].set(xticks=[], yticks=[])
    ax[key].grid(False)
ax["cost"].plot(cost[py, px], "o-", ms=3, label="cost")
ax["cost"].axvline(disparity[py, px], color="C0", ls="--", label="chosen")
ax["cost"].axvline(truth[py, px], color="C2", label="true")
ax["cost"].set(title=f"cost of every possible match for pixel {PIXEL} ({SCENE[surface[py, px]][0]})",
               xlabel="disparity d (px)", ylim=(0, None))
ax["cost"].legend(ncols=3)

print(f"wrong pixels (visible in both)  {wrong[~hidden].mean():.1%}")
print(f"wrong on the blank panel        {wrong[panel & ~hidden].mean():.1%}")
print(f"depth at the pixel              {focal_times_base / max(disparity[py, px], 1e-6):.2f} m, "
      f"true {focal_times_base / truth[py, px]:.2f} m")
print(f"1 px error at 1.2 m / 4 m       {1.2**2 / focal_times_base:.2f} / {4**2 / focal_times_base:.2f} m")
plt.show()
