"""Shortest paths: Dijkstra, A* and Bellman-Ford.

Finds the fastest route on a simulated road map with Dijkstra and A*, and shows on a
small network why a negative link needs Bellman-Ford.
"""
import heapq

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WEIGHT = 1.0           # weight on the compass: 0 = Dijkstra, 1 = A*, more = greedy
MOTORWAY_SPEED = 100   # km/h, other roads 50
LINK_B_A = -4          # length of the adjustable link in the small network
SEED = 1
TOWNS, SIZE = 240, (160, 100)   # map of 160 x 100 km

rng = np.random.default_rng(SEED)


def make_map():
    """Spread-out towns, joined when no third town lies in the circle between them (Gabriel graph)."""
    pos = [rng.uniform(0, SIZE)]
    while len(pos) < TOWNS:             # keep the candidate farthest from all existing towns
        options = rng.uniform(0, SIZE, (8, 2))
        gap = np.linalg.norm(options[:, None] - np.array(pos), axis=2).min(1)
        pos.append(options[gap.argmax()])
    pos = np.array(pos)
    roads = {}
    for i in range(TOWNS):
        for j in range(i + 1, TOWNS):
            length = np.linalg.norm(pos[i] - pos[j])
            to_middle = np.linalg.norm(pos - (pos[i] + pos[j]) / 2, axis=1)
            if length < 28 and (to_middle < length / 2 - 1e-9).sum() == 0 and rng.random() < 0.9:
                roads[i, j] = length
    return pos, roads


def search(links, start, goal, estimate):
    """Best-first search. estimate(v) = guess of the remaining cost; always 0 gives Dijkstra."""
    cost, parent, settled = {start: 0.0}, {start: None}, []
    queue, done = [(0.0, start)], set()
    while queue:
        _, u = heapq.heappop(queue)
        if u in done:                   # an older, worse queue entry
            continue
        done.add(u)
        settled.append(u)
        if u == goal:
            break
        for v, w in links[u]:
            if v not in done and cost[u] + w < cost.get(v, np.inf):
                cost[v] = cost[u] + w
                parent[v] = u
                heapq.heappush(queue, (cost[v] + estimate(v), v))
    return cost, parent, settled


def walk_back(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path


def bellman_ford(n, edges):
    """Row k holds the best distances that use at most k links. One extra round detects negative cycles."""
    rows = [np.array([0.0] + [np.inf] * (n - 1))]
    for _ in range(n):
        new = rows[-1].copy()
        for a, b, w in edges:
            new[b] = min(new[b], rows[-1][a] + w)
        rows.append(new)
    return np.array(rows), bool((rows[-1] < rows[-2]).any())


# --- road map -----------------------------------------------------------
pos, roads = make_map()
nearest = lambda x, y: int(np.linalg.norm(pos - [x, y], axis=1).argmin())
by_length = [[] for _ in pos]
for (i, j), length in roads.items():
    by_length[i].append((j, length))
    by_length[j].append((i, length))
motorway = set()                        # three long routes become motorways
for a, b in [((2, 30), (158, 52)), ((42, 2), (90, 98)), ((115, 2), (132, 98))]:
    path = walk_back(search(by_length, nearest(*a), nearest(*b), lambda v: 0)[1], nearest(*b))
    motorway |= {tuple(sorted(pair)) for pair in zip(path, path[1:])}
minutes = [[(j, 60 * d / (MOTORWAY_SPEED if tuple(sorted((i, j))) in motorway else 50)) for j, d in row]
           for i, row in enumerate(by_length)]
start, goal = nearest(28, 50), nearest(128, 55)
to_goal = np.linalg.norm(pos - pos[goal], axis=1) / MOTORWAY_SPEED * 60   # never more than the true time
runs = {f"A* (weight {WEIGHT:g})": search(minutes, start, goal, lambda v: WEIGHT * to_goal[v]),
        "Dijkstra": search(minutes, start, goal, lambda v: 0)}

# --- small network with one adjustable link -----------------------------
names = ["S", "A", "B", "C", "T"]
edges = [(0, 1, 2), (0, 2, 5), (2, 1, LINK_B_A), (1, 3, 3), (3, 2, 2), (3, 4, 1)]
rows, negative_cycle = bellman_ford(5, edges)
naive = search([[(b, w) for a, b, w in edges if a == u] for u in range(5)], 0, None, lambda v: 0)[0]
naive = np.array([naive[v] for v in range(5)])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["count", "table"]], figsize=(9, 9.5), height_ratios=[2, 1],
                             layout="constrained")
for pair in roads:
    fast = pair in motorway
    ax["map"].plot(*pos[list(pair)].T, color="C3" if fast else "0.8", lw=4 if fast else 1, zorder=1)
cost, parent, settled = runs[f"A* (weight {WEIGHT:g})"]
only_dijkstra = [v for v in runs["Dijkstra"][2] if v not in settled]
ax["map"].scatter(*pos[only_dijkstra].T, s=40, facecolor="w", edgecolor="C6", zorder=2,
                  label="only Dijkstra settles it")
dots = ax["map"].scatter(*pos[settled].T, s=40, c=[cost[v] for v in settled], cmap="Blues", vmin=0, zorder=2,
                         edgecolor="0.4", lw=0.5, label=f"settled with weight {WEIGHT:g}")
ax["map"].plot(*pos[walk_back(parent, goal)].T, color="C1", lw=3.5, zorder=3, label="route")
for v, text, color in [(start, "S", "C5"), (goal, "G", "C7")]:
    ax["map"].scatter(*pos[v], s=190, color=color, zorder=4)
    ax["map"].text(*pos[v], text, color="w", ha="center", va="center", weight="bold", zorder=5)
ax["map"].set(title=f"fastest route: {cost[goal]:.1f} minutes", xlabel="km", aspect="equal")
ax["map"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
fig.colorbar(dots, ax=ax["map"], label="minutes from S", shrink=0.7)

ax["count"].barh(list(runs), [len(r[2]) for r in runs.values()], color=["C0", "C6"])
ax["count"].set(title="towns settled before the goal is final", xlim=(0, TOWNS))

table = np.vstack([rows, naive])
wrong = (naive != rows[4]) & (not negative_cycle)
changed = np.vstack([np.zeros(5, bool), rows[1:] < rows[:-1], wrong])
ax["table"].imshow(np.where(changed, 1, 0), cmap="Blues", vmin=0, vmax=3, aspect="auto")
for (i, j), v in np.ndenumerate(table):
    ax["table"].text(j, i, "∞" if np.isinf(v) else f"{v:g}", ha="center", va="center",
                     weight="bold" if changed[i, j] else "normal")
ax["table"].axhline(5.5, color="k", lw=1)
ax["table"].set(title="Bellman–Ford: " + ("negative cycle!" if negative_cycle else "blue = improved / differs"),
                xticks=range(5), xticklabels=names, yticks=range(7),
                yticklabels=["0 links"] + [f"≤ {k} links" for k in range(1, 6)] + ["Dijkstra"])
ax["table"].grid(False)

for name, (c, p, s) in runs.items():
    print(f"{name:<16} {len(s):>3} towns settled, {c[goal]:.1f} minutes, {len(walk_back(p, goal)) - 1} roads")
print(f"link B -> A = {LINK_B_A}: Bellman-Ford " + ("finds a negative cycle" if negative_cycle else
      ", ".join(f"{a} {d:g}" for a, d in zip(names, rows[4]))))
print("                 Dijkstra says " + ", ".join(f"{a} {d:g}" for a, d in zip(names, naive)))
plt.show()
