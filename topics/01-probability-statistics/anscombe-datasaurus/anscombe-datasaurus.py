"""Anscombe's quartet & the Datasaurus: same statistics, different pictures.

Moves 142 points step by step onto a drawing while the means, standard deviations and correlation stay
the same to two decimals (simulated annealing), and draws Anscombe's four datasets.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "dinosaur"       # dinosaur, star, circle, cross, lines, bullseye
CORRELATION = 0.0        # of the starting cloud (-0.8 to 0.8)
DECIMALS = 2             # 1 = loose, 3 = strict
STEPS = 240_000
SEED = 8

N, MEAN, SD = 142, np.array([54.261, 48.231]), np.array([20.0, 25.0])
CENTRE = (54.26, 48.23)


def loop(points):
    """Closed outline as an array of line segments (start, end)."""
    points = np.array(points, float)
    return np.stack([points, np.roll(points, -1, axis=0)], axis=1)


def ring(cx, cy, radius, corners, factor=(1,)):
    angle = np.pi / 2 + 2 * np.pi * np.arange(corners) / corners
    r = radius * np.resize(factor, corners)
    return loop(np.c_[cx + r * np.cos(angle), cy + r * np.sin(angle)])


DINO = [(4, 74), (11, 60), (21, 52), (33, 51), (45, 55), (55, 53), (62, 59), (67, 70), (71, 82),
        (76, 91), (84, 94), (92, 90), (97, 84), (95, 80), (86, 80), (81, 75), (78, 65), (76, 52),
        (74, 40), (72, 30), (72, 5), (61, 5), (60, 22), (50, 18), (40, 21), (39, 5), (28, 5), (27, 28),
        (21, 38), (13, 46), (7, 57)]
SHAPES = {
    "dinosaur": np.concatenate([loop(DINO), ring(84, 88, 1.5, 8)]),
    "star": ring(54, 50, 44, 10, (1, 0.42)),
    "circle": ring(*CENTRE, np.hypot(*SD), 60),        # the only radius these two SDs allow
    "cross": np.array([[(18, 12), (90, 88)], [(18, 88), (90, 12)]], float),
    "lines": np.array([[(12, y), (96, y)] for y in (12, 31, 50, 69, 88)], float),
    "bullseye": np.concatenate([ring(*CENTRE, 42, 60), ring(*CENTRE, 16, 30)]),
}
start, way = SHAPES[SHAPE][:, 0], SHAPES[SHAPE][:, 1] - SHAPES[SHAPE][:, 0]
length2 = (way**2).sum(1)
spacing = np.clip(0.8 * np.sqrt(length2).sum() / N, 0.5, 3)


def distance(p):
    """From point p to the nearest segment of the drawing."""
    t = np.clip(((p - start) * way).sum(1) / length2, 0, 1)
    d = p - start - t[:, None] * way
    return np.sqrt((d * d).sum(1).min())


def energy(p, k, pts):
    """Distance to the drawing plus a small penalty for crowding point k's neighbours."""
    d2 = ((pts - p)**2).sum(1)
    d2[k] = np.inf
    return max(0.3, distance(p)) + 0.6 * max(0.0, spacing - np.sqrt(d2.min()))


def terms(x, y):
    """All five statistics depend on the data only through the sums of these terms."""
    return x, y, x * x, y * y, x * y


def summary(s):
    mx, my = s[0] / N, s[1] / N
    sx, sy = ((s[2] - N * mx * mx) / (N - 1))**0.5, ((s[3] - N * my * my) / (N - 1))**0.5
    return mx, my, sx, sy, (s[4] - N * mx * my) / ((N - 1) * sx * sy)


def starting_cloud(rng):
    """Random cloud, rescaled so that its five statistics are exact."""
    z = np.clip(rng.normal(size=(N, 2)), [-2.2, -1.7], [2.2, 1.7])
    z = (z - z.mean(0)) / z.std(0, ddof=1)
    z[:, 1] -= np.mean(z[:, 0] * z[:, 1]) * N / (N - 1) * z[:, 0]        # remove the correlation ...
    z[:, 1] /= z[:, 1].std(ddof=1)
    r = CORRELATION + 0.001
    z[:, 1] = r * z[:, 0] + np.sqrt(1 - r * r) * z[:, 1]                  # ... and add the wanted one
    return MEAN + SD * z


def morph(pts, rng):
    pts, total, accepted = pts.copy(), [float(t.sum()) for t in terms(*pts.T)], 0
    target = [round(v * 10**DECIMALS) for v in summary(total)]
    for step in range(STEPS):
        heat = 0.35 * max(0.0, 1 - step / (0.8 * STEPS))**2
        i, j = rng.integers(N, size=2)
        move = rng.normal(0, 4 if rng.random() < 0.15 else 0.6, 2)
        moves = [(i, pts[i] + move)]
        if i != j and rng.random() < 0.7:                # opposite move of a second point: the mean stays put
            moves.append((j, pts[j] - move + rng.normal(0, 0.1, 2)))
        if any(p.min() < 1 or p.max() > 99 for _, p in moves):
            continue
        new = total
        for k, p in moves:
            new = [t + b - a for t, b, a in zip(new, terms(*p.tolist()), terms(*pts[k].tolist()))]
        if [round(v * 10**DECIMALS) for v in summary(new)] != target:    # hard wall: the table may not change
            continue
        if rng.random() >= heat and (sum(energy(p, k, pts) for k, p in moves)
                                     > sum(energy(pts[k], k, pts) for k, _ in moves)):
            continue
        for k, p in moves:
            pts[k] = p
        total, accepted = new, accepted + 1
    return pts, accepted


X = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
QUARTET = {
    "I": (X, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (X, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (X, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": ([8] * 7 + [19] + [8] * 3, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}

# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
before = starting_cloud(rng)
after, accepted = morph(before, rng)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["before"] * 2 + ["after"] * 2, list(QUARTET)], figsize=(9, 7),
                             height_ratios=[2, 1], layout="constrained")
for key, p in [("before", before), ("after", after)]:
    mx, my, sx, sy, r = summary([t.sum() for t in terms(*p.T)])
    for (x0, y0), (x1, y1) in SHAPES[SHAPE]:
        ax[key].plot([x0, x1], [y0, y1], color="C3", lw=1, alpha=0.6)
    ax[key].scatter(*p.T, s=14, color="C0", zorder=3)
    ax[key].axline((mx, my), slope=r * sy / sx, color="C1")
    table = f"{key}: mean ({mx:.2f}, {my:.2f}), SD ({sx:.2f}, {sy:.2f}), r = {r:.2f}"
    ax[key].set(xlim=(0, 100), ylim=(0, 100))
    ax[key].set_title(table.replace("-0.00", "0.00"), fontsize=9)
for key, (x, y) in QUARTET.items():
    slope, intercept = np.polyfit(x, y, 1)
    ax[key].scatter(x, y, s=18, color="C0", zorder=3)
    ax[key].axline((0, intercept), slope=slope, color="C1")
    ax[key].set(xlim=(3, 20), ylim=(2, 14))
    ax[key].set_title(f"{key}: r = {np.corrcoef(x, y)[0, 1]:.2f}, slope {slope:.2f}")

print(f"{'':<8}{'mean x':>9}{'mean y':>9}{'SD x':>8}{'SD y':>8}{'r':>7}{'distance':>11}")
for key, p in [("before", before), ("after", after)]:
    row = summary([t.sum() for t in terms(*p.T)])
    print(f"{key:<8}{row[0]:>9.2f}{row[1]:>9.2f}{row[2]:>8.2f}{row[3]:>8.2f}{round(row[4], 2) + 0:>7.2f}"
          f"{np.mean([distance(q) for q in p]):>11.2f}")
print("(distance: average gap between a point and the drawing)")
print(f"{accepted:,} of {STEPS:,} moves accepted")
plt.show()
