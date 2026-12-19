"""Wasserstein distance & optimal transport.

Moves one cloud of points onto another with the least work, exactly and with
the fast Sinkhorn approximation, and compares the distance with Jensen-Shannon.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "blobs"   # blobs, ring, crescents
OFFSET = 2.0      # horizontal shift of the target
EPSILON = 0.3     # smoothing of the Sinkhorn plan (try 0.01 to 10)
POWER = 2         # cost = distance ** POWER: 1 or 2
T = 0.4           # how far the sand has moved, 0 to 1
N = 48
SEED = 3


def clouds(rng):
    """Source and target points, both centred near the origin."""
    noise = rng.normal(size=(2, N, 2))
    turn = np.pi * (np.arange(N) + 0.5) / N
    left = np.arange(N) < N // 2
    if SHAPE == "blobs":
        return 0.28 * noise[0], 0.17 * noise[1] + np.c_[np.zeros(N), np.where(left, 0.72, -0.72)]
    if SHAPE == "ring":
        bar = np.tile(np.linspace(-0.77, 0.77, N // 2), 2)
        cross = np.where(left[:, None], np.c_[bar, 0 * bar], np.c_[0 * bar, bar])
        return 0.7 * np.c_[np.cos(2 * turn), np.sin(2 * turn)] + 0.04 * noise[0], cross + 0.03 * noise[1]
    arc = 0.8 * np.c_[np.cos(turn), np.sin(turn)] - [0, 0.4]
    return arc + 0.06 * noise[0], arc * [1, -1] + 0.06 * noise[1]


def cost_matrix(x, y):
    return np.linalg.norm(x[:, None] - y[None], axis=2) ** POWER


def exact_distance(x, y):
    """Equal point masses: the best plan is a one-to-one matching."""
    cost = cost_matrix(x, y)
    rows, columns = linear_sum_assignment(cost)
    return cost[rows, columns].mean() ** (1 / POWER), columns


def log_sum_exp(a, axis):
    top = a.max(axis, keepdims=True)
    return (top + np.log(np.exp(a - top).sum(axis, keepdims=True))).squeeze(axis)


def sinkhorn(cost, epsilon, rounds=3000):
    """Rescale rows and columns in turn until both have the right sums (in logs, to avoid underflow)."""
    log_mass = -np.log(len(cost))
    f, g = np.zeros(len(cost)), np.zeros(len(cost))
    for i in range(1, rounds + 1):
        old, f = f, log_mass - log_sum_exp(-cost / epsilon + g, axis=1)          # rows
        g = log_mass - log_sum_exp(-cost / epsilon + f[:, None], axis=0)         # columns
        if i > 1 and abs(np.exp(old - f) - 1).max() < 0.01:
            break
    return np.exp(-cost / epsilon + f[:, None] + g), i


def jensen_shannon(x, y, blur=0.12):
    """JS divergence in bits after blurring the points into densities on a grid."""
    gx, gy = np.linspace(-2, 6, 134), np.linspace(-1.5, 1.5, 51)

    def density(points):
        bump_x = np.exp(-((gx - points[:, :1]) ** 2) / (2 * blur**2))
        bump_y = np.exp(-((gy - points[:, 1:]) ** 2) / (2 * blur**2))
        d = (bump_x.T @ bump_y).ravel()
        return d / d.sum() + 1e-300

    p, q = density(x), density(y)
    m = (p + q) / 2
    return 0.5 * (p @ np.log2(p / m) + q @ np.log2(q / m))


# --- compute ------------------------------------------------------------
source, target0 = clouds(np.random.default_rng(SEED))
target = target0 + [OFFSET, 0]
cost = cost_matrix(source, target)
distance, match = exact_distance(source, target)
plan, rounds = sinkhorn(cost, EPSILON)
plan_cost = (plan * cost).sum() ** (1 / POWER)
spread = np.exp(-(plan * np.log(np.maximum(plan, 1e-300))).sum()) / N             # targets per source point
offsets = np.linspace(-1, 4, 26)
slide = np.array([[exact_distance(source, target0 + [o, 0])[0],
                   jensen_shannon(source, target0 + [o, 0])] for o in offsets])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["exact", "soft"], ["slide", "slide"]], figsize=(9, 7), layout="constrained")
# where each grain ends (on average)
goal = {"exact": target[match], "soft": plan @ target / plan.sum(1, keepdims=True)}
for key, title in [("exact", f"exact plan: W = {distance:.3f}"),
                   ("soft", f"Sinkhorn, ε = {EPSILON}: cost {plan_cost:.3f}, {rounds} rounds")]:
    weights = np.eye(N)[match] / N if key == "exact" else plan
    for i, j in np.argwhere(weights > 0.03 * weights.max()):
        ax[key].plot(*np.c_[source[i], target[j]], color="0.4", lw=0.8,
                     alpha=0.45 * weights[i, j] / weights.max())
    moving = source + T * (goal[key] - source)
    for points, color, label in [(source, "C0", "source"), (target, "C1", "target"),
                                 (moving, "C2", f"on the way, t = {T}")]:
        ax[key].scatter(*points.T, s=22, color=color, edgecolor="white", lw=0.5, label=label, zorder=3)
    ax[key].set(title=title, aspect="equal")
ax["exact"].legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncols=3)
ax["slide"].plot(offsets, slide[:, 0], "C2", lw=2, label=f"Wasserstein distance W{POWER}: keeps growing")
ax["slide"].plot(offsets, slide[:, 1], "C6", lw=2, label="Jensen-Shannon (bits): saturates at 1")
ax["slide"].axvline(OFFSET, color="0.6", ls=":")
ax["slide"].set(xlabel="horizontal offset of the target", ylabel="distance", ylim=(0, None))
ax["slide"].legend()

print(f"exact W{POWER}                 {distance:.3f}")
print(f"Sinkhorn plan, eps {EPSILON}    cost {plan_cost:.3f} after {rounds} rounds")
print(f"targets per source point {spread:.1f} (exact plan: 1)")
print(f"Jensen-Shannon           {jensen_shannon(source, target):.3f} bits")
plt.show()
