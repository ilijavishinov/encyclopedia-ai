"""Looped transformers and Mixture-of-Recursions: one block, applied as often as the task needs.

Every open cell of a maze is a token and must find out whether it can be reached from the start. A small block
(own state + strongest signals of the four neighbours) is trained on 7 x 7 mazes with 3 to 10 rounds. Then it
runs for many more rounds on a bigger maze. A router decides per cell when it is finished. A stack of ten
separately weighted layers is the comparison.
"""
import numpy as np
import matplotlib.pyplot as plt

SIZE = 10             # try 4 or 14: rooms per side; the maze has 2 * SIZE - 1 cells per side
ROUNDS = 80           # rounds of the loop at test time
LIMIT = 0.4           # try 0 (no router) or 0.7: cells with a lower router score are sent off
LAYERS = 10           # layers of the stack = most rounds during training
TRAIN = 180           # training steps, 8 mazes each
C, K = 4, 8           # channels of a cell's state, hidden units of the block
SEED = 2


def make_maze(m, extra, block, rng):
    """Random spanning tree on m x m rooms, plus some extra openings and some blocked passages."""
    n = 2 * m - 1
    free, seen, path = np.zeros((n, n), bool), np.zeros((m, m), bool), [tuple(rng.integers(0, m, 2))]
    while path:
        r, c = path[-1]
        free[2 * r, 2 * c] = seen[r, c] = True
        options = [(r + a, c + b) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))
                   if 0 <= r + a < m and 0 <= c + b < m and not seen[r + a, c + b]]
        if options:
            a, b = options[rng.integers(len(options))]
            free[r + a, c + b] = True
            path.append((a, b))
        else:
            path.pop()
    door, u = np.add.outer(range(n), range(n)) % 2 == 1, rng.random((n, n))
    free = np.where(door, np.where(free, u > block, u < extra), free)
    start = 2 * rng.integers(0, m) * n + 2 * rng.integers(0, m)
    return free, start


def to_graph(mazes):
    """Open cells of all mazes as one list: start flag, distance from the start, neighbours (-1 = none)."""
    start, neighbours, offset = [], [], 0
    for free, s in mazes:
        ids = np.full(free.size, -1)
        ids[free.ravel()] = np.arange(free.sum()) + offset
        grid = np.pad(ids.reshape(free.shape), 1, constant_values=-1)
        around = np.stack([grid[:-2, 1:-1], grid[2:, 1:-1], grid[1:-1, :-2], grid[1:-1, 2:]], -1)
        neighbours.append(around[free])
        start.append(np.flatnonzero(free.ravel()) == s)
        offset += free.sum()
    start, neighbours = np.concatenate(start), np.concatenate(neighbours)
    dist, front = np.where(start, 0.0, np.inf), np.flatnonzero(start)
    while len(front):
        near = np.unique(neighbours[front])
        near = near[(near >= 0)]
        near = near[np.isinf(dist[near])]
        dist[near] = dist[front[0]] + 1
        front = near
    return start, dist, neighbours


def block(w, h, start, neighbours):
    padded = np.vstack([h, np.full(C, -1.0)])
    best = padded[neighbours].argmax(1)                              # strongest neighbour per channel
    source = np.take_along_axis(neighbours, best, 1)
    z = np.hstack([start[:, None], h, padded[source, np.arange(C)]])
    u = np.maximum(z @ w["A"] + w["a"], 0)
    return np.tanh(h + u @ w["B"] + w["b"]), (z, u, source)


def readout(h, head):
    return 1 / (1 + np.exp(-(h @ head[:C] + head[C])))


def train(layers, answer, router, steps, rate, rng):
    """Backpropagation through all rounds. One entry in layers = shared weights."""
    params = [p for w in layers for p in w.values()] + [answer, router]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        start, dist, nb = to_graph([make_maze(4, 0.1, 0.08, rng) for _ in range(8)])
        rounds = int(rng.integers(3, LAYERS + 1)) if len(layers) == 1 else LAYERS
        y, h, tape = dist <= rounds, np.zeros((len(start), C)), []
        for r in range(rounds):
            h, cache = block(layers[r % len(layers)], h, start, nb)
            tape.append((h, *cache))
        grads = [{k: np.zeros_like(x) for k, x in w.items()} for w in layers]
        e = (readout(h, answer) - y) / len(y)
        g_answer, g_router, g = np.append(e @ h, e.sum()), np.zeros(C + 1), np.outer(e, answer[:C])
        for r in reversed(range(rounds)):
            h, z, u, source = tape[r]
            wrong = (readout(h, answer) > 0.5) != y                  # target of the router: still wrong?
            q = (readout(h, router) - wrong) * np.where(wrong, 3, 1) / len(y) / rounds
            g_router += np.append(q @ h, q.sum())
            w, G = layers[r % len(layers)], grads[r % len(layers)]
            g = g * (1 - h ** 2)
            gu = g @ w["B"].T * (u > 0)
            gz = gu @ w["A"].T
            for k, x in (("A", z.T @ gu), ("a", gu.sum(0)), ("B", u.T @ g), ("b", g.sum(0))):
                G[k] += x
            g = np.vstack([g + gz[:, 1:C + 1], np.zeros(C)])
            np.add.at(g, (source, np.arange(C)), gz[:, C + 1:])      # index -1 is the padding row
            g = g[:-1]
        flat = [x for G in grads for x in G.values()] + [g_answer, g_router]
        scale = min(1, 1 / np.sqrt(sum((x ** 2).sum() for x in flat)))
        for p, x, a, b in zip(params, flat, m, v):                   # Adam
            a += 0.1 * (x * scale - a)
            b += 0.01 * ((x * scale) ** 2 - b)
            p -= rate * min(1, 2 - 2 * t / steps) * a / (1 - 0.9 ** t) / (np.sqrt(b / (1 - 0.99 ** t)) + 1e-8)


def run(layers, answer, router, graph, limit):
    """Share of correct cells after every round, final answers, and the rounds each cell took part in."""
    start, dist, nb = graph
    h, active, used = np.zeros((len(start), C)), np.ones(len(start), bool), np.zeros(len(start))
    correct = []
    for r in range(ROUNDS):
        if len(layers) == 1 or r < len(layers):
            h = np.where(active[:, None], block(layers[r % len(layers)], h, start, nb)[0], h)
            used += active
            active &= readout(h, router) >= limit
        correct.append(((readout(h, answer) > 0.5) == np.isfinite(dist)).mean())
    return np.array(correct), readout(h, answer), used


rng = np.random.default_rng(SEED)
loop = [{"A": rng.normal(0, 0.5, (2 * C + 1, K)), "a": rng.normal(0, 0.3, K),
         "B": rng.normal(0, 0.35, (K, C)), "b": rng.normal(0, 0.1, C)}]
answer, router = np.append(rng.normal(0, 0.5, C), 0.0), np.append(rng.normal(0, 0.1, C), 0.0)
train(loop, answer, router, TRAIN, 0.02, rng)
stack, answer2 = [{k: x.copy() for k, x in loop[0].items()} for _ in range(LAYERS)], answer.copy()
train(stack, answer2, router.copy(), 40, 0.004, rng)                 # from here on separate weights

free, s = make_maze(SIZE, 0.08, 0.04, rng)
graph = to_graph([(free, s)])
curves = {"looped block": run(loop, answer, router, graph, LIMIT),
          f"stack of {LAYERS} layers": run(stack, answer2, router, graph, 0)}
used, longest = curves["looped block"][2], graph[1][np.isfinite(graph[1])].max()
weights = sum(x.size for x in loop[0].values())
print(f"maze {free.shape[0]} x {free.shape[1]}, longest path {longest:.0f} steps")
for (name, (correct, *_)), n in zip(curves.items(), (weights, weights * LAYERS)):
    print(f"{name:20} {n:5} weights, correct after 10 rounds {correct[9]:.0%}, "
          f"after {ROUNDS} {correct[-1]:.0%}")
print(f"work saved by the router: {1 - used.mean() / ROUNDS:.0%}")

fig, ax = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
pictures = [(p, f"{name}: judged reachable", "Blues", 1.3) for name, (_, p, _) in curves.items()]
pictures.append((used, "rounds each cell takes part in", "Greens", used.max()))
for a, (values, title, cmap, top) in zip(ax.flat, pictures):
    image = np.full(free.shape, np.nan)
    image[free] = values
    a.imshow(image, cmap=plt.get_cmap(cmap).with_extremes(bad="0.3"), vmin=0, vmax=top)
    a.plot(s % len(free), s // len(free), "o", color="C1", ms=8)
    a.set(title=title, xticks=[], yticks=[])
for (name, (correct, *_)), style in zip(curves.items(), ("-", "--")):
    ax[1, 1].plot(range(1, ROUNDS + 1), correct, style, lw=2, label=name)
ax[1, 1].set(title="cells judged correctly", xlabel="rounds", ylim=(0, 1.04))
ax[1, 1].legend()
plt.show()
