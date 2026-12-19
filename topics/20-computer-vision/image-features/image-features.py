"""Image features: edges, HOG and SIFT from image gradients.

Two pictures of the same random shapes, the second one turned, resized and darker.
SIFT keypoints are found and matched; the known transformation tells which matches are right.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter

# --- knobs (same as on the page) ---------------------------------------
TURN = 25             # image B: rotation in degrees
SCALE = 1.0           # image B: size
LIGHT = 0.7           # image B: brightness factor
RATIO = 0.8           # ratio test, 1 = accept every nearest neighbour
FINGERPRINT = "sift"  # sift, upright (window not turned), patch (raw brightness)
BLUR, EDGE = 1.0, 0.06  # Canny: smoothing and threshold
SEED = 2

H, W = 96, 128
rng = np.random.default_rng(SEED)
angle = np.deg2rad(TURN)
ROT = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
MIDDLE = np.array([W / 2, H / 2])
shapes = [(rng.uniform(0, [W, H]), rng.uniform(4, 15), rng.uniform(0, 3), rng.uniform(0.45, 1),
           rng.integers(3), rng.uniform(0.1, 0.9)) for _ in range(26)]


def picture(second):
    """Brightness of the scene; image B looks it up through the inverse transformation."""
    total = 0
    for a, b in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]:      # four samples per pixel
        p = np.stack(np.meshgrid(np.arange(W) + a, np.arange(H) + b), -1)
        if second:
            p = (p - MIDDLE) @ ROT / SCALE + MIDDLE                            # @ ROT turns backwards
        v = 0.5 + 0.1 * np.sin(p[..., 0] / 31) * np.cos(p[..., 1] / 23)
        for c, r, turn, flat, kind, value in shapes:
            axes = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            q = (p - c) @ axes / [r, r * flat]
            x, y = q[..., 0], q[..., 1]
            inside = [x**2 + y**2 < 1, (abs(x) < 0.9) & (abs(y) < 0.9), (y > -0.7) & (y < 0.9 - 1.6 * abs(x))]
            v[inside[kind]] = value
        total = total + v / 4
    return np.clip(total * (LIGHT if second else 1) + rng.normal(0, 0.012, (H, W)), 0, 1)


def gradient(im):
    gy, gx = np.gradient(im)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def canny(im):
    """Keep the ridges of the gradient; weak edge pixels survive only next to a strong one."""
    m, t = gradient(gaussian_filter(im, BLUR))
    d = np.round(t / (np.pi / 4)).astype(int) % 4
    ridge = np.zeros(im.shape, bool)
    for k, (dy, dx) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        ahead, behind = np.roll(m, (-dy, -dx), (0, 1)), np.roll(m, (dy, dx), (0, 1))
        ridge |= (d == k) & (m >= ahead) & (m > behind)
    parts, _ = label(ridge & (m > 0.4 * EDGE), np.ones((3, 3)))
    return np.isin(parts, np.unique(parts[ridge & (m > EDGE)])) & (parts > 0)


def hog(im, cell=8, bins=9):
    """Gradient strength by direction in each tile, normalised over groups of 2 x 2 tiles."""
    m, t = gradient(im)
    b = (t % np.pi / np.pi * bins).astype(int) % bins
    tiles = np.stack([np.where(b == k, m, 0).reshape(H // cell, cell, W // cell, cell).sum((1, 3))
                      for k in range(bins)], -1)
    blocks = np.concatenate([tiles[:-1, :-1], tiles[1:, :-1], tiles[:-1, 1:], tiles[1:, 1:]], -1)
    return blocks / np.sqrt((blocks**2).sum(-1, keepdims=True) + 0.03)


def descriptor(m, t, x, y, s, turn):
    """4 x 4 histograms of 8 gradient directions in a window turned by `turn`: 128 numbers."""
    r = round(10.5 * s)
    h, w = m.shape
    b, a = np.mgrid[max(1, y - r):min(h - 1, y + r + 1), max(1, x - r):min(w - 1, x + r + 1)]
    m, t, a, b = m[b, a], t[b, a], a - x, b - y
    u = (np.cos(turn) * a + np.sin(turn) * b) / (3 * s) + 1.5
    v = (np.cos(turn) * b - np.sin(turn) * a) / (3 * s) + 1.5
    q = (t - turn) / (2 * np.pi) * 8 % 8
    m = m * np.exp(-((u - 1.5)**2 + (v - 1.5)**2) / 8)
    out = np.zeros((6, 6, 8))                                      # one tile of margin, cut off below
    ok = (u > -1) & (v > -1) & (u < 4) & (v < 4)
    u, v, q, m = u[ok] + 1, v[ok] + 1, q[ok], m[ok]
    for i in (0, 1):                                               # share each gradient between neighbours
        for j in (0, 1):
            for k in (0, 1):
                fu, fv, fq = u.astype(int), v.astype(int), q.astype(int)
                w = m * abs(1 - i - (u - fu)) * abs(1 - j - (v - fv)) * abs(1 - k - (q - fq))
                np.add.at(out, (np.minimum(fv + j, 5), np.minimum(fu + i, 5), (fq + k) % 8), w)
    d = out[1:5, 1:5].ravel()
    d = np.minimum(d / max(np.linalg.norm(d), 1e-9), 0.2)          # limit single strong edges
    return d / max(np.linalg.norm(d), 1e-9)


def keypoints(im):
    """Extrema of the difference of Gaussians: rows of x, y, size, direction; and their descriptors."""
    points, prints, base = [], [], gaussian_filter(im, 1.5)
    for octave in range(3):
        sigma = 1.6 * 2 ** (np.arange(5) / 3)
        G = [base] + [gaussian_filter(base, np.sqrt(max(s**2 - 1.6**2, 0))) for s in sigma]
        D = np.diff(np.array(G[1:]), axis=0)
        peak = ((D == maximum_filter(D, 3)) | (D == minimum_filter(D, 3))) & (abs(D) > 0.008)
        for s, y, x in np.argwhere(peak[1:-1, 5:-5, 5:-5]) + [1, 5, 5]:
            d = D[s]
            xx = d[y, x + 1] + d[y, x - 1] - 2 * d[y, x]
            yy = d[y + 1, x] + d[y - 1, x] - 2 * d[y, x]
            xy = (d[y + 1, x + 1] - d[y + 1, x - 1] - d[y - 1, x + 1] + d[y - 1, x - 1]) / 4
            if xx * yy - xy**2 <= 0 or (xx + yy)**2 / (xx * yy - xy**2) > 12.1:
                continue                                           # on an edge: free to slide along it
            m, t = gradient(G[s + 1])
            yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
            near = m * np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * (1.5 * sigma[s])**2))
            hist = np.bincount((np.round(t / np.pi * 18).astype(int) % 36).ravel(), near.ravel(), 36)
            hist = np.roll(hist, 1) + 2 * hist + np.roll(hist, -1)
            top = (hist >= np.roll(hist, 1)) & (hist > np.roll(hist, -1))
            mains = np.flatnonzero(top & (hist >= 0.8 * hist.max()))
            for k in mains if FINGERPRINT == "sift" else [0]:
                turn = k * np.pi / 18 if FINGERPRINT == "sift" else 0
                points.append([(x + 0.5) * 2**octave, (y + 0.5) * 2**octave, sigma[s] * 2**octave, turn])
                if FINGERPRINT == "patch":
                    rows, cols = [np.clip(c + np.arange(-7, 8, 2), 0, n - 1) for c, n in zip((y, x), m.shape)]
                    prints.append(G[0][np.ix_(rows, cols)].ravel())
                else:
                    prints.append(descriptor(m, t, x, y, sigma[s], turn))
        base = G[4].reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2).mean((1, 3)) if octave < 2 else None
    return np.array(points).reshape(-1, 4), np.array(prints)


A, B = picture(False), picture(True)
(pa, da), (pb, db) = keypoints(A), keypoints(B)

# --- match: nearest fingerprint, accepted if clearly closer than the second nearest ---
dist = np.linalg.norm(da[:, None] - db[None], axis=-1)
best = dist.argmin(1)
elsewhere = np.hypot(*(pb[best, None, :2] - pb[None, :, :2]).transpose(2, 0, 1)) > 2
second = np.where(elsewhere, dist, np.inf).min(1)
accept = dist.min(1) < RATIO * second if RATIO < 1 else np.ones(len(da), bool)
target = (pa[:, :2] - MIDDLE) @ ROT.T * SCALE + MIDDLE
right = np.hypot(*(target - pb[best, :2]).T) < 2.5 * max(1, SCALE) + 0.3 * pb[best, 2]
good = (accept & right).sum()
print(f"keypoints A / B: {len(pa)} / {len(pb)}, accepted matches: {accept.sum()}, correct: {good}")
ea, eb = canny(A), canny(B)
print(f"edge pixels A / B: {ea.sum()} / {eb.sum()}")
ha, hb = hog(A).ravel(), hog(B).ravel()
similarity = ha @ hb / np.linalg.norm(ha) / np.linalg.norm(hb)
print(f"HOG: {ha.size} numbers, similarity of A and B: {similarity:.2f}")

# --- figure -------------------------------------------------------------
fig, axes = plt.subplot_mosaic("MM;EF", figsize=(9, 7.2), layout="constrained", height_ratios=[1.35, 1])
axes["M"].imshow(np.hstack([A, np.ones((H, 4)), B]), cmap="gray", vmin=0, vmax=1)
for pts, shift in (pa, 0), (pb, W + 4):
    for x, y, s, turn in pts:
        axes["M"].add_patch(plt.Circle((x + shift, y), 2 * s, fill=False, ec="C1", lw=0.8))
for i in np.flatnonzero(accept):
    (x1, y1), (x2, y2) = pa[i, :2], pb[best[i], :2]
    axes["M"].plot([x1, x2 + W + 4], [y1, y2], color="C2" if right[i] else "C3", lw=1)
axes["M"].set_title(f"{good} of {accept.sum()} accepted matches are correct (red = wrong)")
axes["E"].imshow(np.where(ea, 0, 0.6 + 0.4 * A), cmap="gray", vmin=0, vmax=1)
axes["E"].set_title("edges of image A (Canny)")
axes["F"].imshow(A, cmap="gray", vmin=-0.5, vmax=1.2)
blocks = hog(A)
tiles = np.mean([blocks[..., 9 * k:9 * k + 9] for k in range(4)], 0)
for (j, i, k), v in np.ndenumerate(tiles / tiles.max()):
    t = (k + 0.5) / 9 * np.pi + np.pi / 2                          # draw along the edge, across the gradient
    if v > 0.15:
        ends = 4 * v * np.array([-1, 1])
        axes["F"].plot(8 * i + 7.5 + ends * np.cos(t), 8 * j + 7.5 + ends * np.sin(t), color="C1", lw=1.3)
axes["F"].set_title("HOG: edge directions per tile")
for ax in axes.values():
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
plt.show()
