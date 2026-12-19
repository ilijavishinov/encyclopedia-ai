"""Maximum flow & minimum cut.

Finds the largest flow through a small network with augmenting paths, reads off the
bottleneck, and uses the same algorithm to clean a noisy two-colour image.
"""
from collections import deque

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CAPACITY_A_C = 5   # capacity of the pipe A -> C (on the bottleneck)
SMOOTHNESS = 1.0   # price (lambda) for two neighbouring pixels with different labels
NOISE = 1.0        # standard deviation of the image noise
SEED = 2

NODES = {"s": (0, 0), "A": (1, 0.8), "B": (1, -0.8), "C": (2.1, 0.8), "D": (2.1, -0.8), "t": (3.1, 0)}
PIPES = {("s", "A"): 10, ("s", "B"): 8, ("B", "A"): 3, ("A", "C"): CAPACITY_A_C, ("A", "D"): 4, ("B", "D"): 6,
         ("D", "C"): 4, ("C", "t"): 9, ("D", "t"): 8}


class Network:
    """Links are stored in pairs: link e and its reverse e ^ 1. room[e] is the residual capacity."""

    def __init__(self):
        self.out, self.head, self.room = {}, [], []

    def add(self, a, b, capacity, backward=0.0):
        for u, v, c in [(a, b, capacity), (b, a, backward)]:
            self.out.setdefault(u, []).append(len(self.head))
            self.head.append(v)
            self.room.append(c)

    def levels(self, s):
        """Breadth-first search through links with room left: steps from s for every reachable node."""
        level, queue = {s: 0}, deque([s])
        while queue:
            u = queue.popleft()
            for e in self.out[u]:
                if self.room[e] > 1e-9 and self.head[e] not in level:
                    level[self.head[e]] = level[u] + 1
                    queue.append(self.head[e])
        return level

    def max_flow(self, s, t):
        """Dinic: use up all shortest routes, recompute the levels, repeat. Returns all augmenting paths."""
        paths = []
        while t in (level := self.levels(s)):
            tried = dict.fromkeys(self.out, 0)       # links of u that turned out to be useless
            route, u = [], s
            while True:
                if u == t:                           # a route: send what its narrowest link allows
                    amount = min(self.room[e] for e in route)
                    for e in route:
                        self.room[e] -= amount
                        self.room[e ^ 1] += amount   # this much may be pushed back later
                    paths.append((amount, [s] + [self.head[e] for e in route]))
                    route, u = [], s
                elif tried[u] < len(self.out[u]):
                    e = self.out[u][tried[u]]
                    if self.room[e] > 1e-9 and level.get(self.head[e]) == level[u] + 1:
                        route.append(e)
                        u = self.head[e]
                    else:
                        tried[u] += 1
                elif route:                          # dead end: step back and skip this link
                    u = self.head[route.pop() ^ 1]
                    tried[u] += 1
                else:
                    break
        return paths


# --- small network ------------------------------------------------------
net = Network()
for (a, b), c in PIPES.items():
    net.add(a, b, c)
paths = net.max_flow("s", "t")
flow = {pipe: c - net.room[2 * i] for i, (pipe, c) in enumerate(PIPES.items())}
source_side = set(net.levels("s"))              # what s still reaches when no route is left
cut = [(a, b) for a, b in PIPES if a in source_side and b not in source_side]

# --- image: every pixel is a node, source = object, sink = background ---
H, W = 34, 44
y, x = np.mgrid[:H, :W]
ring = np.hypot(x - 15, y - 16)
clean = ((ring < 11.5) & (ring > 5) | (x > 24) & (x < 40) & (y > 14.5) & (y < 17.6)
         | (x > 33) & (x < 40) & (y > 14) & (y < 24))
image = clean + np.random.default_rng(SEED).normal(0, NOISE, (H, W))
evidence = (2 * image - 1) / (2 * NOISE**2)     # log-likelihood ratio: positive speaks for "object"


def segment(price):
    grid = Network()
    for r in range(H):
        for c in range(W):
            v = evidence[r, c]
            grid.add("source", (r, c), max(v, 0))      # cutting this link = calling the pixel background
            grid.add((r, c), "sink", max(-v, 0))       # cutting this link = calling the pixel object
            for q in [(r + 1, c), (r, c + 1)]:
                if q[0] < H and q[1] < W:
                    grid.add((r, c), q, price, price)
    grid.max_flow("source", "sink")
    reached = grid.levels("source")
    return np.array([[(r, c) in reached for c in range(W)] for r in range(H)])


def energy(label):
    changes = (label[1:] != label[:-1]).sum() + (label[:, 1:] != label[:, :-1]).sum()
    return -evidence[label].sum() + SMOOTHNESS * changes


alone, smooth = image > 0.5, segment(SMOOTHNESS)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1])
ax = top.subplots()
for (a, b), c in PIPES.items():
    p, q = np.array(NODES[a]), np.array(NODES[b])
    color = "C7" if (a, b) in cut else "C0"
    ax.plot(*np.c_[p, q], color="0.88", lw=2.2 * c, solid_capstyle="butt", zorder=1)
    ax.plot(*np.c_[p, q], color=color, lw=2.2 * flow[a, b], solid_capstyle="butt", zorder=2)
    ax.annotate("", p + 0.62 * (q - p), p + 0.6 * (q - p), arrowprops=dict(arrowstyle="-|>", color="k"))
    ax.text(*(p + 0.35 * (q - p)), f"{flow[a, b]:g}/{c}", ha="center", va="center", weight="bold", zorder=4,
            bbox=dict(boxstyle="round,pad=0.15", fc="w", ec=color, lw=0.8))
for v, p in NODES.items():
    ax.scatter(*p, s=650, color="C5" if v in source_side else "C1", zorder=5)
    ax.text(*p, v, color="w", ha="center", va="center", weight="bold", fontsize=13, zorder=6)
total, cut_size = sum(amount for amount, _ in paths), sum(PIPES[e] for e in cut)
ax.set(title=f"maximum flow {total:g} = capacity of the cut (red) {cut_size:g}", ylim=(-1.15, 1.15))
ax.axis("off")

panels = bottom.subplots(1, 3)
panels[0].imshow(image, cmap="Blues")
panels[0].set_title("noisy image")
colours = np.array([[0.93, 0.93, 0.93], [0.15, 0.49, 0.88], [0.93, 0.28, 0.28]])    # background, object, wrong
for p, label, name in [(panels[1], alone, "each pixel alone"),
                       (panels[2], smooth, f"minimum cut, λ = {SMOOTHNESS:g}")]:
    p.imshow(colours[np.where(label != clean, 2, label.astype(int))])
    p.set_title(f"{name}: {np.mean(label != clean):.1%} wrong (red)")
for p in panels:
    p.set(xticks=[], yticks=[])
    p.grid(False)

for k, (amount, route) in enumerate(paths, 1):
    print(f"augmentation {k}   {' > '.join(route)}   +{amount:g}")
print(f"maximum flow     {total:g}")
print(f"minimum cut      {', '.join(a + ' > ' + b for a, b in cut)} = {cut_size:g}")
print(f"wrong pixels     alone {np.mean(alone != clean):.1%}, minimum cut {np.mean(smooth != clean):.1%}")
print(f"energy           alone {energy(alone):.0f}, minimum cut {energy(smooth):.0f}, "
      f"true shape {energy(clean):.0f}")
plt.show()
