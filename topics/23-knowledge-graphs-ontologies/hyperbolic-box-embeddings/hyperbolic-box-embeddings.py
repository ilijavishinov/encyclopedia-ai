"""Hyperbolic & box embeddings.

Part 1 places a regular tree in the hyperbolic disk and on a flat map and compares
the distances. Part 2 trains one box per concept so that overlaps match the data.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CHILDREN = 2
DEPTH = 5
STEP_LENGTH = 1.0   # hyperbolic length of one tree edge
SOFTNESS = 0.1      # softness beta of the box walls, 0 = hard walls
COOL_DOWN = False   # shrink the softness to 0.01 while training
SEED = 17


# --- part 1: a tree in the Poincare disk ---------------------------------
def make_tree(children, depth):
    parent, level = [-1], [0]
    for i in range(sum(children**k for k in range(depth))):
        parent += [i] * children
        level += [level[i] + 1] * children
    n = len(parent)
    D = np.zeros((n, n))
    for i in range(1, n):                             # a node is one step further away than its parent
        D[i, :i] = D[:i, i] = D[parent[i], :i] + 1
    return np.array(parent), np.array(level), D


def to_centre(z, a):
    """The move of the disk that takes a to the centre (points are complex numbers)."""
    return (z - a) / (1 - np.conj(a) * z)


def hyperbolic_distance(Z):
    gap = abs(Z[:, None] - Z[None]) ** 2
    room = 1 - abs(Z) ** 2
    return np.arccosh(1 + 2 * gap / np.outer(room, room))


def place_in_disk(parent, step):
    """Move a node to the centre, put its children one step away in the free directions, move back."""
    Z = np.zeros(len(parent), complex)
    radius = np.tanh(step / 2)                        # a point at this radius has hyperbolic distance `step`
    for i in range(len(parent)):
        kids = np.flatnonzero(parent == i)
        back = [] if i == 0 else [parent[i]]          # the direction of the parent is taken
        first = np.pi / 2 if i == 0 else np.angle(to_centre(Z[parent[i]], Z[i]))
        for j, kid in enumerate(kids):
            angle = first + 2 * np.pi * (j + len(back)) / (len(kids) + len(back))
            Z[kid] = to_centre(radius * np.exp(1j * angle), -Z[i])
    return Z


def place_flat(parent, level, D, rng, rounds=60):
    """Flat map: start from a fan, then repeatedly move pairs towards their tree distance."""
    n, angle = len(D), np.zeros(len(D))
    for i in range(1, n):
        k = (i - 1) % CHILDREN - (CHILDREN - 1) / 2
        angle[i] = angle[parent[i]] + 2 * np.pi / CHILDREN ** level[i] * k
    X = np.c_[level * np.cos(angle), level * np.sin(angle)] + rng.normal(0, 0.01, (n, 2))
    i, j = np.triu_indices(n, 1)
    big = D.max() ** 2
    for eta in big * (0.03 / big) ** np.linspace(0, 1, rounds):
        for k in rng.permutation(len(i)):
            a, b, goal = i[k], j[k], D[i[k], j[k]]
            gap = X[a] - X[b]
            length = np.hypot(*gap) + 1e-9
            move = min(1, eta / goal**2) * (length - goal) / 2 * gap / length
            X[a] -= move
            X[b] += move
    return X


def compare(D_map, D):
    """Ratio map distance / tree distance for all pairs, after the best common rescaling."""
    pairs = np.triu_indices(len(D), 1)
    ratio = D_map[pairs] / D[pairs]
    ratio *= ratio.sum() / (ratio**2).sum()
    return ratio, D[pairs]


# --- part 2: box embeddings ----------------------------------------------
COUNT = {"dog": 3, "cat": 3, "bat": 1, "eagle": 1, "parrot": 2, "penguin": 2}
SETS = {"animal": list(COUNT), "mammal": ["dog", "cat", "bat"], "bird": ["eagle", "parrot", "penguin"],
        "pet": ["dog", "cat", "parrot"], "flyer": ["bat", "eagle", "parrot"], **{k: [k] for k in COUNT}}
NAMES = list(SETS)
member = np.array([[kind in SETS[c] for kind in COUNT] for c in NAMES]) * np.array(list(COUNT.values()))
TARGET = (member @ (member > 0).T / member.sum(1)[:, None]).T      # TARGET[a, b] = P(a | b)
others = ~np.eye(len(NAMES), dtype=bool)


def soft(x, beta):                                    # soft version of max(0, x)
    return np.maximum(0, x) if beta <= 0 else beta * np.logaddexp(0, x / beta)


def soft_slope(x, beta):
    return (x > 0).astype(float) if beta <= 0 else 1 / (1 + np.exp(-np.clip(x / beta, -500, 500)))


def shares(low, high, beta):
    """P(a | b) = volume of the overlap / volume of b, plus the pieces needed for the gradient."""
    overlap = np.minimum(high[:, None], high[None]) - np.maximum(low[:, None], low[None])
    width = high - low
    p = np.prod(soft(overlap, beta) / np.maximum(soft(width, beta), 1e-9)[None], axis=2)
    return np.clip(p, 1e-9, 1 - 1e-6), overlap, width


def train_boxes(rng, steps=1500):
    centre = rng.normal(size=(len(NAMES), 2))
    # corners[0] = lower, corners[1] = upper walls
    corners = np.stack([centre - 0.15, centre + 0.15])
    m, v, history = np.zeros_like(corners), np.zeros_like(corners), []
    for t in range(1, steps + 1):
        beta = SOFTNESS * (0.01 / SOFTNESS) ** (t / steps) if COOL_DOWN and SOFTNESS > 0.01 else SOFTNESS
        low, high = corners
        p, overlap, width = shares(low, high, beta)
        history.append(abs(p - TARGET)[others].mean())
        g = -(TARGET - (1 - TARGET) * p / (1 - p)) * others        # d cross-entropy / d log p
        pull = g[:, :, None] * np.where(soft(overlap, beta) > 1e-12,
                                        soft_slope(overlap, beta) / np.maximum(soft(overlap, beta), 1e-12), 0)
        a_sets_top, a_sets_bottom = high[:, None] < high[None], low[:, None] > low[None]
        own = g.sum(0)[:, None] * soft_slope(width, beta) / np.maximum(soft(width, beta), 1e-9)
        up = (pull * a_sets_top).sum(1) + (pull * ~a_sets_top).sum(0) - own
        down = -(pull * a_sets_bottom).sum(1) - (pull * ~a_sets_bottom).sum(0) + own
        grad = np.clip(np.stack([down, up]) / 10, -5, 5)
        m += 0.1 * (grad - m)
        v += 0.001 * (grad**2 - v)
        corners = corners - 0.01 * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)     # Adam
    return corners, shares(*corners, beta)[0], history


# --- compute ------------------------------------------------------------
parent, level, D = make_tree(CHILDREN, DEPTH)
Z = place_in_disk(parent, STEP_LENGTH)
X = place_flat(parent, level, D, np.random.default_rng(SEED))
disk, steps = compare(hyperbolic_distance(Z), D)
flat, _ = compare(np.hypot(*(X[:, None] - X[None]).T), D)
(low, high), P, history = train_boxes(np.random.default_rng(SEED))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["disk", "flat"], ["dist", "boxes"]], figsize=(9, 8.5), layout="constrained")
t = np.linspace(0, 1, 12)
for i in range(1, len(parent)):
    first = i
    while parent[first] > 0:
        first = parent[first]                         # colour by the branch below the root
    color, p = f"C{first - 1}", parent[i]
    # shortest way: straight after moving p to the centre
    line = to_centre(t * to_centre(Z[i], Z[p]), -Z[p])
    ax["disk"].plot(line.real, line.imag, color=color, lw=1)
    ax["disk"].plot(Z[i].real, Z[i].imag, ".", color=color)
    ax["flat"].plot(*X[[p, i]].T, ".-", color=color, lw=1)
ax["disk"].add_patch(plt.Circle((0, 0), 1, fill=False, color="0.4"))
ax["disk"].set_title(f"hyperbolic disk: error {abs(disk - 1).mean():.1%}")
ax["flat"].set_title(f"flat map: error {abs(flat - 1).mean():.1%}")
for key in ("disk", "flat"):
    ax[key].set_aspect("equal")
    ax[key].axis("off")

for ratio, color, shift, label in [(disk, "C0", -0.12, "hyperbolic"), (flat, "C1", 0.12, "flat")]:
    for k in np.unique(steps):
        d = ratio[steps == k] * k
        ax["dist"].plot([k + shift] * 2, [d.min(), d.max()], color=color, lw=1.2)
        ax["dist"].plot(k + shift, d.mean(), "o", ms=4, color=color, label=label if k == 1 else None)
ax["dist"].plot([0, steps.max()], [0, steps.max()], "k--", lw=1, label="perfect")
ax["dist"].set(title="mean and range of distances", xlabel="distance in the tree",
               ylabel="distance on the map")
ax["dist"].legend()

for i, name in enumerate(NAMES):
    leaf = name in COUNT
    ax["boxes"].add_patch(plt.Rectangle(low[i], *(high[i] - low[i]), facecolor=f"C{i}",
                                        alpha=0.35 if leaf else 0.1))
    ax["boxes"].add_patch(plt.Rectangle(low[i], *(high[i] - low[i]), fill=False, edgecolor=f"C{i}",
                                        lw=1 if leaf else 2))
    x, y = (low[i] + high[i]) / 2 if leaf else (low[i][0] + 0.03, high[i][1] - 0.15 * [0, 1, 0, 1, 2][i])
    ax["boxes"].text(x, y, name, ha="center" if leaf else "left", va="center" if leaf else "top",
                     fontsize=9, fontweight="normal" if leaf else "bold")
ax["boxes"].autoscale_view()
ax["boxes"].set(title=f"concepts as boxes: error {history[-1]:.3f}", xticks=[], yticks=[])
ax["boxes"].grid(False)

print(f"tree                 {len(D)} nodes, {CHILDREN} children, depth {DEPTH}")
print(f"average error        disk {abs(disk - 1).mean():.1%}, flat map {abs(flat - 1).mean():.1%}")
print(f"stretch / squeeze    disk {disk.max() / disk.min():.2f}, flat map {flat.max() / flat.min():.1f}")
print(f"box error            {history[0]:.3f} at the start, {history[-1]:.3f} after training")
pet = NAMES.index("pet")
for other in ["animal", "mammal", "bird", "flyer"]:
    a = NAMES.index(other)
    print(f"P({other} | pet)".ljust(21) + f"{P[a, pet]:.0%} (data {TARGET[a, pet]:.0%})")
plt.show()
