"""Graph traversal: breadth-first and depth-first search.

Explores a simulated map with both searches. The code differs in one thing only:
BFS continues with the oldest waiting node (queue), DFS with the newest (stack).
"""
from collections import deque

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORLD = "field"        # field (random walls) or maze
WALL_DENSITY = 0.20    # field: share of blocked cells
KNOCKED_OUT = 0.10     # maze: share of inner walls removed, 0 gives a tree
SHUFFLE = False        # DFS tries the neighbours in random order
SEED = 4
WIDTH, HEIGHT = 31, 25

rng = np.random.default_rng(SEED)


def make_map():
    """True = free cell. Returns the map, the start and the goal as (x, y)."""
    if WORLD == "field":
        free = rng.random((WIDTH, HEIGHT)) >= WALL_DENSITY
        start, goal = (7, 12), (26, 4)
    else:                                  # carve a maze: random depth-first walk in steps of two
        free = np.zeros((WIDTH, HEIGHT), bool)
        free[1, 1], trail = True, [(1, 1)]
        while trail:
            x, y = trail[-1]
            options = [(a, b) for a, b in [(2, 0), (-2, 0), (0, 2), (0, -2)]
                       if 0 < x + a < WIDTH and 0 < y + b < HEIGHT and not free[x + a, y + b]]
            if not options:
                trail.pop()
                continue
            a, b = options[rng.integers(len(options))]
            free[x + a // 2, y + b // 2] = free[x + a, y + b] = True
            trail.append((x + a, y + b))
        for x in range(1, WIDTH - 1):
            for y in range(1, HEIGHT - 1):
                if (x + y) % 2 and rng.random() < KNOCKED_OUT:
                    free[x, y] = True
        start, goal = (1, HEIGHT - 2), (WIDTH - 2, 1)
    free[start] = free[goal] = True
    return free, start, goal


def neighbours(cell):
    x, y = cell
    around = [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)]
    return [c for c in around if 0 <= c[0] < WIDTH and 0 <= c[1] < HEIGHT and free[c]]


def bfs(start):
    parent, order, memory = {start: None}, [], []
    queue = deque([start])
    while queue:
        cell = queue.popleft()             # the oldest waiting cell
        order.append(cell)
        for c in neighbours(cell):
            if c not in parent:            # mark when queued, so nothing is queued twice
                parent[c] = cell
                queue.append(c)
        memory.append(len(queue))
    return parent, order, memory


def dfs(start):
    parent, order, memory = {start: None}, [start], [1]
    stack = [(start, iter(neighbours(start)))]
    while stack:
        cell, untried = stack[-1]          # the newest cell
        for c in untried:
            if c not in parent:
                parent[c] = cell
                options = neighbours(c)
                if SHUFFLE:
                    rng.shuffle(options)
                stack.append((c, iter([tuple(map(int, o)) for o in options])))
                order.append(c)
                memory.append(len(stack))
                break
        else:
            stack.pop()                    # dead end: go back one cell
    return parent, order, memory


def route(parent, goal):
    if goal not in parent:
        return []
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def count_pieces():
    seen, sizes = set(), []
    for cell in zip(*np.nonzero(free)):
        if cell not in seen:
            piece = bfs(cell)[0]
            seen |= set(piece)
            sizes.append(len(piece))
    return sizes


# --- compute ------------------------------------------------------------
free, start, goal = make_map()
runs = {"BFS (queue)": bfs(start), "DFS (stack)": dfs(start)}
sizes = count_pieces()
n = int(free.sum())
m = int((free[1:] & free[:-1]).sum() + (free[:, 1:] & free[:, :-1]).sum())

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["BFS (queue)", "DFS (stack)"], ["memory", "memory"]],
                             figsize=(10, 7), height_ratios=[2, 1], layout="constrained")
for k, (name, (parent, order, memory)) in enumerate(runs.items()):
    found = np.full((WIDTH, HEIGHT), np.nan)
    found[tuple(np.array(order).T)] = np.arange(len(order))
    path = np.array(route(parent, goal))
    ax[name].imshow(np.where(free, 1.0, 0.55).T, cmap="gray", vmin=0, vmax=1, origin="lower")
    ax[name].imshow(found.T, cmap="Blues", vmin=-0.15 * n, vmax=n, origin="lower")
    if len(path):
        ax[name].plot(*path.T, color="C7", lw=2)
    ax[name].plot(*start, "o", color="C5", ms=11)
    ax[name].plot(*goal, "o", color="C7", ms=11)
    ax[name].set(title=f"{name}: " + (f"route of {len(path) - 1} steps" if len(path) else "no route"),
                 xticks=[], yticks=[])
    ax[name].grid(False)
    ax["memory"].plot(np.arange(1, len(memory) + 1), memory, color=f"C{k}", label=name)
ax["memory"].set(title="nodes in memory (colour above: light = found early)", xlabel="nodes visited",
                 ylim=(0, None))
ax["memory"].legend()

for name, (parent, order, memory) in runs.items():
    path = route(parent, goal)
    before = order.index(goal) if path else len(order)
    steps = len(path) - 1 if path else "none"
    print(f"{name}   route {steps}, visited before the goal {before}, peak memory {max(memory)}")
print(f"free cells n = {n}, links m = {m}, connected pieces c = {len(sizes)} (largest {max(sizes) / n:.0%})")
print(f"independent cycles m - n + c = {m - n + len(sizes)}")
plt.show()
