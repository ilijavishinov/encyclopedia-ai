"""Keypoints & pose estimation: from heatmaps to skeletons.

Two drawn people, the heatmaps and affinity fields a (noisy) network would output, and the real
algorithms that follow: read each peak, connect joints into people, score the result.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CELL = 8                # side of a heatmap cell in pixels: 2, 4, 8, 16
READING = "centre"      # centre, quarter, soft-argmax, parabola
CONNECT = "nearest"     # nearest, affinity
DISTANCE = 45           # distance between the two people, 20 to 150 pixels
NOISE = 0.04            # noise in the network output, 0 to 0.12
SEED = 11

WIDTH, HEIGHT, SIGMA = 320, 190, 7
JOINTS = ["head", "neck", "r shoulder", "r elbow", "r wrist", "l shoulder", "l elbow", "l wrist",
          "r hip", "r knee", "r ankle", "l hip", "l knee", "l ankle"]
TOLERANCE = 2 * np.array([26, 79, 79, 72, 62, 79, 72, 62, 107, 87, 89, 107, 87, 89]) / 1000   # COCO: 2 sigma
LIMBS = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
         (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13)]
SHAPES = np.array([
    [(0, -74), (0, -52), (-17, -48), (-37, -38), (-55, -55), (17, -48), (33, -28), (40, -5),
     (-10, 2), (-15, 38), (-24, 72), (10, 2), (17, 38), (20, 72)],
    [(2, -70), (0, -49), (-17, -45), (-40, -32), (-63, -24), (17, -45), (38, -50), (52, -70),
     (-10, 5), (-20, 38), (-17, 74), (10, 5), (13, 40), (26, 72)]], float)
people = SHAPES + np.array([[[160 - DISTANCE / 2, 98]], [[160 + DISTANCE / 2, 98]]])
rng = np.random.default_rng(SEED)


def cell_centres(cell, width, height):
    return np.meshgrid(*[(np.arange(int(np.ceil(n / cell))) + 0.5) * cell for n in (width, height)])


def heatmap(points, cell, width, height):
    """A bump of height 1 at every point, plus network noise."""
    x, y = cell_centres(cell, width, height)
    d2 = np.min([(x - px)**2 + (y - py)**2 for px, py in points], axis=0)
    return np.exp(-d2 / (2 * SIGMA**2)) + NOISE * rng.normal(size=d2.shape)


def affinity_field(a, b, cell):
    """Arrows pointing from a to b in all cells near the limb, averaged over people."""
    x, y = cell_centres(cell, WIDTH, HEIGHT)
    field, count = np.zeros(x.shape + (2,)), np.zeros(x.shape)
    for person in people:
        start, step = person[a], person[b] - person[a]
        length = np.hypot(*step)
        ux, uy = step / length
        along, aside = (x - start[0]) * ux + (y - start[1]) * uy, (x - start[0]) * uy - (y - start[1]) * ux
        near = (along > -2) & (along < length + 2) & (abs(aside) < max(5, 0.6 * cell))
        field[near] += ux, uy
        count += near
    return field / np.maximum(count, 1)[..., None] + NOISE * rng.normal(size=field.shape)


def read_peak(h, row, col, cell, how):
    """Position of the peak in pixels, refined between the cells."""
    r = int(np.ceil(2.5 * SIGMA / cell)) + 1
    padded = np.pad(h, r)                              # zeros around the map
    c = padded[row:row + 2 * r + 1, col:col + 2 * r + 1]    # window centred on the brightest cell
    dx = dy = 0.0
    if how == "quarter":
        dx, dy = 0.25 * np.sign(c[r, r + 1] - c[r, r - 1]), 0.25 * np.sign(c[r + 1, r] - c[r - 1, r])
    elif how == "soft-argmax":
        k = np.arange(-r, r + 1)
        w = np.exp(12 * (c - 1))
        dx, dy = (w.sum(0) @ k) / w.sum(), (w.sum(1) @ k) / w.sum()
    elif how == "parabola":                            # Newton step on the log of the bump
        z = np.log(np.maximum(c[r - 1:r + 2, r - 1:r + 2], 1e-3))
        slope = np.array([z[1, 2] - z[1, 0], z[2, 1] - z[0, 1]]) / 2
        xy = (z[2, 2] - z[0, 2] - z[2, 0] + z[0, 0]) / 4
        curve = np.array([[z[1, 2] - 2 * z[1, 1] + z[1, 0], xy], [xy, z[2, 1] - 2 * z[1, 1] + z[0, 1]]])
        if np.linalg.det(curve) > 1e-9 and curve[0, 0] < 0:
            dx, dy = np.clip(-np.linalg.solve(curve, slope), -1, 1)
    return np.array([(col + 0.5 + dx) * cell, (row + 0.5 + dy) * cell])


def find_peaks(h):
    """Local maxima above 0.45, at least 13 pixels apart."""
    p = np.pad(h, 1)
    top = np.max([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]], axis=0)
    cells = sorted(np.argwhere((h > 0.45) & (h >= top)), key=lambda rc: -h[tuple(rc)])
    keep = []
    for rc in cells:
        if all(np.hypot(*(rc - k)) * CELL > 13 for k in keep):
            keep.append(rc)
    return np.array([read_peak(h, *rc, CELL, READING) for rc in keep]).reshape(-1, 2)


def connect(found, a, b):
    """Greedy matching of joints a with joints b, best pair first."""
    field = affinity_field(a, b, CELL)
    pairs = []
    for i, p in enumerate(found[a]):
        for j, q in enumerate(found[b]):
            length = np.hypot(*(q - p)) + 1e-9
            if CONNECT == "nearest":
                score, good = -length, length < 90
            else:                                      # does the field agree with the line from p to q?
                line = p + np.linspace(0.04, 0.96, 12)[:, None] * (q - p)
                col, row = (line / CELL).astype(int).T
                score = (field[row, col] @ (q - p)).mean() / length
                good = score > 0.25
            if good:
                pairs.append((score, i, j))
    used_a, used_b, matches = set(), set(), []
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j), matches.append((i, j))
    return matches


# --- detect, connect, score ---------------------------------------------
found = [find_peaks(heatmap(people[:, j], CELL, WIDTH, HEIGHT)) for j in range(len(JOINTS))]
miss_by = [np.linalg.norm(p[:, None] - people[None, :, j], axis=-1) for j, p in enumerate(found)]
owner = [d.argmin(1) for d in miss_by]                 # which person does this joint really belong to?
errors = np.concatenate([d.min(1) for d in miss_by])
skeletons = [{1: i} for i in range(len(found[1]))]     # one skeleton per neck, grown limb by limb
limbs = []
for a, b in LIMBS:
    for i, j in connect(found, a, b):
        who = next((k for k, s in enumerate(skeletons) if s.get(a) == i), None)
        if who is not None:
            skeletons[who][b] = j
        limbs.append((a, b, i, j, who, owner[a][i] != owner[b][j]))


def oks(skeleton, person):
    area = 0.53 * np.prod(np.ptp(person, axis=0))      # usual estimate from the bounding box
    d2 = np.full(len(JOINTS), np.inf)                  # a missing joint earns nothing
    for j, i in skeleton.items():
        d2[j] = np.sum((found[j][i] - person[j])**2)
    return np.exp(-d2 / (2 * area * TOLERANCE**2)).mean()


scores = [max([oks(s, p) for s in skeletons], default=0) for p in people]

# average reading error for 200 random joint positions
CELLS, METHODS = [2, 4, 8, 16], {"centre": "C3", "quarter": "C4", "soft-argmax": "C6", "parabola": "C2"}
table = {m: [] for m in METHODS}
for cell in CELLS:
    miss = {m: 0 for m in METHODS}
    for _ in range(200):
        true = (3 + rng.random(2)) * max(cell, SIGMA)
        h = heatmap([true], cell, 7 * max(cell, SIGMA), 7 * max(cell, SIGMA))
        row, col = np.unravel_index(h.argmax(), h.shape)
        for m in METHODS:
            miss[m] += np.hypot(*(read_peak(h, row, col, cell, m) - true)) / 200
    for m in METHODS:
        table[m].append(miss[m])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["scene", "scene"], ["reading", "credit"]], figsize=(9, 8.4),
                             height_ratios=[1.7, 1], layout="constrained")
s = ax["scene"]
wrist = heatmap(people[:, 4], CELL, WIDTH, HEIGHT)
s.imshow(wrist, extent=(0, wrist.shape[1] * CELL, wrist.shape[0] * CELL, 0), cmap="Oranges", vmin=0, vmax=1.4)
for a, b, i, j, who, wrong in limbs:
    (x0, y0), (x1, y1) = found[a][i], found[b][j]
    s.plot([x0, x1], [y0, y1], color=["C0", "C2", "0.5"][min(2, who if who is not None else 2)], lw=3)
    if wrong:
        s.plot([x0, x1], [y0, y1], "--", color="C7", lw=3)
s.plot(*np.concatenate(people).T, "o", ms=11, mfc="none", mec="0.4", label="true joint")
s.plot(*np.concatenate(found).T, "ko", ms=4, label="detected")
s.plot([], [], "--", color="C7", lw=3, label="joins two different people")
s.set(title=f"heatmap of the right wrist and the skeletons ({CONNECT}, peak: {READING})",
      xlim=(0, WIDTH), ylim=(HEIGHT, 0))
s.legend(loc="lower right")
s.grid(False)
for m, color in METHODS.items():
    ax["reading"].plot(CELLS, table[m], "o-", color=color, label=m)
ax["reading"].plot(CELLS, 0.3826 * np.array(CELLS), "k--", lw=1, label="0.38 × cell side")
ax["reading"].set(title="reading error, 200 random joints", xscale="log",
                  xlabel="heatmap cell side (px)", ylabel="mean error (px)")
ax["reading"].set_xticks(CELLS, CELLS)
ax["reading"].minorticks_off()
ax["reading"].legend()
d = np.linspace(0, 16, 100)
area = 0.53 * np.prod(np.ptp(people[0], axis=0))
for j, name in [(0, "head"), (4, "wrist"), (8, "hip")]:
    ax["credit"].plot(d, np.exp(-d**2 / (2 * area * TOLERANCE[j]**2)), label=name)
ax["credit"].set(title="OKS credit for one joint, left person", xlabel="error (px)", ylim=(0, 1.02))
ax["credit"].legend()

print(f"joints found          {len(errors)} (28 exist), mean error {errors.mean():.1f} px")
print(f"limbs joining 2 people {sum(l[-1] for l in limbs)} of {len(limbs)}")
print(f"OKS left / right      {scores[0]:.2f} / {scores[1]:.2f}")
print("reading error at", CELL, "px ", ", ".join(f"{m} {table[m][CELLS.index(CELL)]:.2f}" for m in METHODS))
plt.show()
