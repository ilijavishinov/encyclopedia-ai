"""Search with LLMs: independent chains, beam search, best-first search and MCTS on a number puzzle.

Reach a target number in six moves (+7, x2, x3, -5). A simulated model proposes moves,
a simulated judge says whether the target is still reachable, and is sometimes wrong.
"""
import heapq
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
JUDGE_RIGHT = 0.8   # chance that the judge is right about a state (0.5 = coin toss)
CURIOSITY = 0.5     # exploration constant c of MCTS
BUDGET = 96         # thoughts written or judged, for the printed table and the picture
PUZZLES = 80
PICTURE = 6         # which puzzle is drawn
SEED = 10

MOVES, LARGEST, MAX_BUDGET = 6, 999, 1600
rng = np.random.default_rng(SEED)


def children(x):
    return [y for y in (x + 7, 2 * x, 3 * x, x - 5) if 0 < y <= LARGEST]


@lru_cache(maxsize=None)
def reachable(x, target, left):
    return x == target or (left > 0 and any(reachable(y, target, left - 1) for y in children(x)))


def closeness(x, target):
    return np.exp(-abs(np.log(x / target)))


class Puzzle:
    """Start, target, and a judge that never changes its mind about a state."""

    def __init__(self):
        while True:
            self.start, self.target = int(rng.integers(1, 10)), int(rng.integers(20, 300))
            if [reachable(self.start, self.target, m) for m in (MOVES - 1, MOVES)] == [False, True]:
                break                                      # it needs all six moves
        self.opinions, self.habits = {}, {}

    def judge(self, x, depth):
        if (x, depth) not in self.opinions:
            truth = reachable(x, self.target, MOVES - depth)
            says_yes = truth == (rng.random() < JUDGE_RIGHT)
            self.opinions[x, depth] = 0.7 * says_yes + 0.3 * closeness(x, self.target)
        return self.opinions[x, depth]

    def habit(self, x):
        """The model's own move probabilities: it prefers to come closer to the target."""
        if x not in self.habits:
            w = np.exp([2 * closeness(y, self.target) for y in children(x)])
            self.habits[x] = list(zip(children(x), (w / w.sum()).tolist()))
        return self.habits[x]


def chain_success(p, x, depth=0):
    """Exact probability that one chain, sampled from the model's habits, hits the target."""
    if x == p.target or depth == MOVES:
        return float(x == p.target)
    return sum(w * chain_success(p, y, depth + 1) for y, w in p.habit(x))


# Each search returns (cost when the target was found or inf, total cost, edges for the picture).
def beam(p, width):
    keep, cost, edges = [p.start], 0, []
    for depth in range(1, MOVES + 1):
        level = {}
        for x in keep:
            for y in children(x):
                cost += 2                                  # write it and judge it
                edges.append((depth, x, y))
                if y == p.target:
                    return cost, cost, edges
                level[y] = p.judge(y, depth)
        keep = sorted(level, key=level.get, reverse=True)[:width]
    return np.inf, cost, edges


def best_first(p, budget):
    heap, seen, cost, edges = [(-1.0, p.start, 0)], set(), 0, []
    while heap and cost < budget:
        _, x, depth = heapq.heappop(heap)                  # the most promising state anywhere
        for y in children(x) if depth < MOVES else []:
            cost += 2
            if (y, depth + 1) in seen:
                continue
            seen.add((y, depth + 1))
            edges.append((depth + 1, x, y))
            if y == p.target:
                return cost, cost, edges
            heapq.heappush(heap, (-p.judge(y, depth + 1), y, depth + 1))
    return np.inf, cost, edges


class Node:
    def __init__(self, x, depth, prior):
        self.x, self.depth, self.prior = x, depth, prior
        self.visits, self.total, self.kids = 0, 0.0, None


def mcts(p, budget):
    root, cost, edges = Node(p.start, 0, 1.0), 0, []
    root.visits, root.total = 1, 0.5
    root.kids = [Node(y, 1, w) for y, w in p.habit(p.start)]
    for _ in range(4 * budget):
        if cost >= budget:
            break
        path = [root]
        while path[-1].visits and path[-1].kids:           # walk down: results so far + curiosity
            n = path[-1]
            bonus, unknown = CURIOSITY * n.visits**0.5, n.total / n.visits
            path.append(max(n.kids, key=lambda k: (k.total / k.visits if k.visits else unknown)
                            + bonus * k.prior / (1 + k.visits)))
        leaf = path[-1]
        if leaf.visits == 0:
            cost += 2
            edges.append((leaf.depth, path[-2].x, leaf.x))
            if leaf.x == p.target:
                return cost, cost, edges
            if leaf.depth < MOVES:
                leaf.kids = [Node(y, leaf.depth + 1, w) for y, w in p.habit(leaf.x)]
        value = 0.0 if leaf.depth == MOVES else p.judge(leaf.x, leaf.depth)
        for n in path:                                     # pass the score up to the root
            n.visits += 1
            n.total += value
    return np.inf, cost, edges


# --- compute ------------------------------------------------------------
puzzles = [Puzzle() for _ in range(PUZZLES)]
budgets = np.geomspace(24, MAX_BUDGET, 70)
p_chain = np.array([chain_success(p, p.start) for p in puzzles])
hits = {"best-first search": np.array([best_first(p, MAX_BUDGET)[0] for p in puzzles]),
        "Monte Carlo tree search": np.array([mcts(p, MAX_BUDGET)[0] for p in puzzles])}
widths = [1, 2, 3, 4, 6, 8, 12, 16, 24, 33]
beams = np.array([[(r[1], r[0] < np.inf) for r in (beam(p, b) for p in puzzles)] for b in widths]).mean(1)


def solved_by_chains(budget):
    return np.mean(1 - (1 - p_chain) ** (budget // MOVES))


# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
top, bottom = fig.subfigures(2, 1)
shown, width = puzzles[PICTURE % PUZZLES], max(1, round(BUDGET / (8 * MOVES)))
results = [(f"beam search, width {width}", beam(shown, width), "C1"), ("MCTS", mcts(shown, BUDGET), "C0")]
for ax, (name, (hit, cost, edges), color) in zip(top.subplots(1, 2, sharey=True), results):
    for depth, x, y in edges:
        alive = reachable(y, shown.target, MOVES - depth)
        ax.semilogy([depth - 1, depth], [x, y], color=color, lw=0.8, alpha=0.5)
        ax.plot(depth, y, "o", ms=4, color="C2" if alive else "0.5")
    ax.axhline(shown.target, color="C2", ls="--")
    found = f"found after {hit}" if hit < np.inf else f"not found with {cost}"
    ax.set(title=f"{name}: {found}", xlabel=f"moves from {shown.start} (green: can reach {shown.target})")
ax = bottom.subplots()
ax.semilogx(budgets, list(map(solved_by_chains, budgets)), color="C3", label="independent chains")
ax.plot(*beams.T, "o-", color="C1", label="beam search, width 1 to 33")
for (name, hit), color in zip(hits.items(), ["C6", "C0"]):
    ax.plot(budgets, [(hit <= b).mean() for b in budgets], color=color, label=name)
ax.set(xlabel="thoughts written or judged per puzzle", ylabel="puzzles solved", ylim=(0, 1.03))
ax.legend()

print(f"one chain finds the target in {p_chain.mean():.2%} of cases; judge right in {JUDGE_RIGHT:.0%}\n")
table = (BUDGET, 400, MAX_BUDGET)
rows = {"independent chains": [solved_by_chains(b) for b in table],
        "beam search": [np.mean([beam(p, round(b / 48) or 1)[0] < np.inf for p in puzzles]) for b in table],
        **{name: [(hit <= b).mean() for b in table] for name, hit in hits.items()}}
print(f"{'puzzles solved with a budget of':<32}" + "".join(f"{b:>7}" for b in table))
for name, values in rows.items():
    print(f"{name:<32}" + "".join(f"{v:>7.0%}" for v in values))
plt.show()
