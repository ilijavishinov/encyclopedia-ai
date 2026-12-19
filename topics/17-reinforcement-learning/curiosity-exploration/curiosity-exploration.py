"""Exploration by curiosity: counting, prediction error and random network distillation.

A house with six rooms, one reward in the last of them and a television that
shows random pictures. Four agents get different reasons to explore; only the
bonus differs. See who finds the reward and who ends up watching TV.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TV_ON = True
BONUS_SIZE = 0.1       # β
EPSILON = 0.05         # share of random steps
PREDICTOR_RATE = 0.01  # learning speed of the predictor
STEPS = 5000           # the page goes on to 6000
RUNS = 5               # independent agents per method
SEED = 0

GAMMA, TRIP, PICTURES, HIDDEN, FEATURES, BATCH = 0.97, 200, 8, 24, 16, 8
HOUSE = """
.....#.....#....G
.....#.....#.....
...........#.....
TT...#.....#.....
###.####.#####.##
.....#.....#.....
.....#...........
.....#.....#.....
S....#.....#.....
""".split()
COLOR = {"random": "C3", "count": "C2", "curiosity": "C4", "RND": "C0"}

# --- the house as tables ---------------------------------------------------
grid = np.array([list(row) for row in HOUSE])
cells = np.argwhere(grid != "#")                             # (row, column) of every free cell
number = {tuple(p): i for i, p in enumerate(cells)}
N = len(cells)
NEXT = np.array([[number.get((r + dr, c + dc), i) for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]]
                 for i, (r, c) in enumerate(cells)])         # walls: stay where you are
kind = grid[tuple(cells.T)]
START, GOAL, TV = np.flatnonzero(kind == "S")[0], np.flatnonzero(kind == "G")[0], (kind == "T") & TV_ON
# every view the agent can have: one per cell, eight per TV cell
views = [(i, p) for i in range(N) for p in (range(PICTURES) if TV[i] else [-1])]
first_view = np.array([[v[0] for v in views].index(i) for i in range(N)])
view_cell = np.array([i for i, _ in views])
ROWS, COLS = grid.shape
LOOK = np.zeros((len(views), ROWS + COLS + N + PICTURES))    # what the agent sees
for v, (i, p) in enumerate(views):
    LOOK[v, [cells[i, 0], ROWS + cells[i, 1]]] = 1
    LOOK[v, ROWS + COLS + i] = 0.5
    if p >= 0:
        LOOK[v, ROWS + COLS + N + p] = 1.5
PLAIN = LOOK[first_view].copy()                              # the same without the TV picture
PLAIN[:, ROWS + COLS + N:] = 0
moves = [(i, a) for i in range(N) for a in range(4)]
MOVE_IN = np.array([np.r_[PLAIN[i], np.eye(4)[a]] for i, a in moves])       # input of the curious predictor
share = np.zeros((len(moves), len(views)))                   # chance of each view after each move
for m, (i, a) in enumerate(moves):
    share[m, view_cell == NEXT[i, a]] = 1 / np.sum(view_cell == NEXT[i, a])
into = np.array([NEXT[i, a] for i, a in moves])


class Predictor:
    """One small ReLU network per run, trained with Adam."""

    def __init__(self, inputs, rng):
        self.p = [rng.normal(size=(RUNS, inputs, HIDDEN)) * np.sqrt(2 / inputs), np.zeros((RUNS, 1, HIDDEN)),
                  rng.normal(size=(RUNS, HIDDEN, FEATURES)) * 0.1 * np.sqrt(2 / HIDDEN), np.zeros((RUNS, 1, FEATURES))]
        self.m, self.v, self.t = [0 * p for p in self.p], [0 * p for p in self.p], 0

    def __call__(self, x):
        self.h = np.maximum(x @ self.p[0] + self.p[1], 0)
        return self.h @ self.p[2] + self.p[3]

    def learn(self, x, target):
        d = 2 * (self(x) - target) / BATCH
        e = (d @ self.p[2].swapaxes(1, 2)) * (self.h > 0)
        grads = [x.swapaxes(1, 2) @ e, e.sum(1, keepdims=True), self.h.swapaxes(1, 2) @ d, d.sum(1, keepdims=True)]
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= PREDICTOR_RATE * m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def explore(method, rng):
    runs = np.arange(RUNS)
    visits, view_visits = np.zeros((RUNS, N)), np.zeros((RUNS, len(views)))
    reward, bonus = np.zeros((RUNS, N)), np.zeros((RUNS, N))
    if method in ("curiosity", "RND"):
        # φ: a fixed random network, standardised over all views
        eye = np.maximum(LOOK @ rng.normal(size=(RUNS, LOOK.shape[1], HIDDEN)), 0) @ rng.normal(size=(RUNS, HIDDEN, FEATURES))
        phi = (eye - eye.mean(1, keepdims=True)) / (eye.std(1, keepdims=True) + 1e-9)
        net = Predictor(MOVE_IN.shape[1] if method == "curiosity" else LOOK.shape[1], rng)
    memory = np.zeros((RUNS, STEPS, 2), int)                 # move and view of every step

    def novelty():
        """How interesting is each cell right now?"""
        out = np.zeros((RUNS, N))
        if method == "count":
            per_view = 1 / np.sqrt(view_visits + 1)
        elif method == "RND":
            per_view = ((net(LOOK) - phi) ** 2).sum(2)
        elif method == "curiosity":                          # average surprise on entering the cell
            guess = net(MOVE_IN)
            error = (guess**2).sum(2) - 2 * (guess * (share @ phi)).sum(2) + (phi**2).sum(2) @ share.T
            np.add.at(out.T, into, error.T)
            return out / np.bincount(into, minlength=N)
        else:
            return out
        np.add.at(out.T, view_cell, per_view.T)
        return out / np.bincount(view_cell)

    def plan():
        """Value iteration over the cells seen so far; unseen cells keep their promised value."""
        seen, V = visits > 0, BONUS_SIZE * bonus / (1 - GAMMA)
        V[seen] = 0
        gain, keep = reward + BONUS_SIZE * bonus, GAMMA * (reward == 0)
        for _ in range(40):
            V = np.where(seen, (gain + keep * V)[:, NEXT].max(2), V)
        return gain + keep * V                               # worth of stepping onto each cell

    scale = np.ones((RUNS, 1))
    bonus = novelty()
    if method in ("curiosity", "RND"):
        scale = bonus.mean(1, keepdims=True)
    bonus = bonus / scale
    here = np.full(RUNS, START)
    visits[runs, here] += 1
    worth, found, goals, watched, seen_share = plan(), np.full(RUNS, np.inf), np.zeros(RUNS), np.zeros(RUNS), []
    for t in range(STEPS):
        options = worth[runs[:, None], NEXT[here]]
        best = options >= options.max(1, keepdims=True) - 1e-12
        a = np.where(rng.random(RUNS) < EPSILON, rng.integers(4, size=RUNS), (best * rng.random((RUNS, 4))).argmax(1))
        move, here = here * 4 + a, NEXT[here, a]
        view = first_view[here] + np.where(TV[here], rng.integers(PICTURES, size=RUNS), 0)
        visits[runs, here] += 1
        view_visits[runs, view] += 1
        watched += kind[here] == "T"
        memory[:, t] = np.c_[move, view]
        if method in ("curiosity", "RND"):                   # train on this step and seven remembered ones
            pick = np.c_[np.full(RUNS, t), rng.integers(0, t + 1, (RUNS, BATCH - 1))]
            m, v = memory[runs[:, None], pick].transpose(2, 0, 1)
            net.learn(MOVE_IN[m] if method == "curiosity" else LOOK[v], phi[runs[:, None], v])
        at_goal = here == GOAL
        found = np.where(at_goal & np.isinf(found), t + 1, found)
        goals += at_goal
        reward[at_goal, GOAL] = 1
        if method == "count" or t % 40 == 39:
            bonus = novelty() / scale
        if t % 5 == 4 or np.any(visits[runs, here] == 1):
            worth = plan()
        here = np.where(at_goal | ((t + 1) % TRIP == 0), START, here)
        seen_share.append((visits > 0).mean())
    return visits, novelty() / scale, np.array(seen_share), found, goals, watched / STEPS


# --- compute ------------------------------------------------------------
results = {method: explore(method, np.random.default_rng(SEED)) for method in COLOR}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["count", "curiosity", "RND"], ["b count", "b curiosity", "b RND"], ["seen"] * 3],
                             figsize=(11, 7.5), layout="constrained")


def picture(values):
    out = np.full(grid.shape, np.nan)
    out[tuple(cells.T)] = values
    return out


print(f"{'method':<11}{'cells seen':>11}{'reward first found (median)':>29}{'times reached':>15}{'time at the TV':>16}")
for method, (visits, bonus, seen, found, goals, watched) in results.items():
    ax["seen"].plot(np.arange(STEPS) + 1, seen, color=COLOR[method], lw=2.5, label=method)
    median = np.sort(found)[(RUNS - 1) // 2]
    first = "never" if np.isinf(median) else f"step {median:.0f}"
    print(f"{method:<11}{seen[-1]:>11.0%}{first:>29}{goals.mean():>15.1f}{watched.mean():>16.0%}")
    if method == "random":
        continue
    for key, values, title in [(method, np.sqrt(visits[0]), f"{method}: where it has been"),
                               (f"b {method}", np.clip(bonus[0], 0, 1), f"{method}: bonus at the end")]:
        ax[key].imshow(picture(values), vmin=0, vmax=None if key == method else 1)
        ax[key].set_facecolor("0.45")
        for mark, where in [("start", START), ("★", GOAL)] + [("TV", np.flatnonzero(kind == "T")[0])]:
            ax[key].text(cells[where, 1], cells[where, 0], mark, ha="center", va="center", fontsize=8, color="C1", weight="bold")
        ax[key].set(title=title, xticks=[], yticks=[])
        ax[key].grid(False)
ax["seen"].set(title=f"share of cells seen, mean of {RUNS} runs", xlabel="steps", ylim=(0, 1.04))
ax["seen"].legend(loc="lower right")
plt.show()
