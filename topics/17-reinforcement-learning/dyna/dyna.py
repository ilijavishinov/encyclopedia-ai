"""Dyna: learning a model and practising in imagination.

Q-learning in a maze, plus n imagined updates per real step from a learned
table of what each action did. Also shows what happens when the world changes.
"""
import heapq

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 10                 # imagined steps per real step
ORDER = "random"       # which memories to practise: random, prioritized
EPSILON = 0.1          # exploration rate
ALPHA = 0.5            # learning rate
KAPPA = 0.001          # curiosity bonus of Dyna-Q+
EPISODES = 50
RUNS = 20
SEED = 0

GAMMA, ROWS, COLS = 0.95, 6, 9
UP, RIGHT, DOWN, LEFT = range(4)
MAZE = {"start": (2, 0), "goal": (0, 8), "walls": {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}}
# the changing world: a wall across row 3 whose gap moves from the right end to the left end
CHANGING = {"start": (5, 3), "goal": (0, 8), "walls": {(3, c) for c in range(8)}}
LATER, CHANGE_AT, STEPS = {(3, c) for c in range(1, 9)}, 1000, 3000


class Dyna:
    def __init__(self, world, n, order, kappa, rng):
        self.start, self.goal, self.walls = world["start"], world["goal"], world["walls"]
        self.n, self.order, self.kappa, self.rng = n, order, kappa, rng
        self.Q = {}                         # (state, action) -> value
        self.model = {}                     # (state, action) -> (reward, next state, time of last real try)
        self.pairs = []                     # the keys of the model, for random picks
        self.before = {}                    # state -> pairs that lead to it
        self.queue, self.priority = [], {}  # prioritized sweeping: largest surprise first
        self.state, self.time = self.start, 0

    def values(self, s):
        return [self.Q.get((s, a), 0.0) for a in range(4)]

    def world_step(self, s, a):
        r, c = s[0] + (a == DOWN) - (a == UP), s[1] + (a == RIGHT) - (a == LEFT)
        s2 = (r, c) if 0 <= r < ROWS and 0 <= c < COLS and (r, c) not in self.walls else s
        return float(s2 == self.goal), s2

    def remember(self, pair, reward, s2, when):
        if pair not in self.model:
            self.pairs.append(pair)
        self.model[pair] = (reward, s2, when)
        self.before.setdefault(s2, set()).add(pair)

    def surprise(self, pair):
        """Difference between what the model predicts for this pair and its current value."""
        reward, s2, when = self.model[pair]
        bonus = self.kappa * (self.time - when) ** 0.5
        future = 0.0 if s2 == self.goal else GAMMA * max(self.values(s2))
        return reward + bonus + future - self.Q.get(pair, 0.0)

    def practise(self, pair):
        self.Q[pair] = self.Q.get(pair, 0.0) + ALPHA * self.surprise(pair)

    def push(self, pair):
        size = abs(self.surprise(pair))
        if size > max(1e-4, self.priority.get(pair, 0)):
            self.priority[pair] = size
            heapq.heappush(self.queue, (-size, pair))

    def step(self):
        s = self.state
        q = self.values(s)
        best = [a for a in range(4) if q[a] == max(q)]
        a = int(self.rng.random() * 4) if self.rng.random() < EPSILON else best[int(self.rng.random() * len(best))]
        reward, s2 = self.world_step(s, a)
        self.time += 1
        if self.kappa:                      # Dyna-Q+ also imagines untried actions: "nothing happens"
            for b in range(4):
                if (s, b) not in self.model:
                    self.remember((s, b), 0.0, s, 0)
        self.remember((s, a), reward, s2, self.time)
        if self.order == "random":
            self.practise((s, a))           # the real step
            for u in self.rng.random(self.n):
                self.practise(self.pairs[int(u * len(self.pairs))])
        else:
            self.push((s, a))
            done = 0
            while self.queue and done <= self.n:
                size, pair = heapq.heappop(self.queue)
                if self.priority.get(pair) != -size:
                    continue                # an outdated entry
                self.priority[pair] = 0
                self.practise(pair)
                for earlier in [*self.before.get(pair[0], ()), pair]:
                    self.push(earlier)      # whoever leads here may be surprised now
                done += 1
        self.state = self.start if reward else s2
        return reward


def episode_lengths(n, order, seed):
    agent, lengths, count = Dyna(MAZE, n, order, 0.0, np.random.default_rng(seed)), [], 0
    while len(lengths) < EPISODES:
        count += 1
        if agent.step() or count == 3000:
            lengths.append(count)
            agent.state, count = agent.start, 0
    return lengths, agent


def goals_reached(n, order, kappa, seed):
    agent, rewards = Dyna(CHANGING, n, order, kappa, np.random.default_rng(seed)), []
    for t in range(1, STEPS + 1):
        if t == CHANGE_AT:
            agent.walls = LATER
        rewards.append(agent.step())
    return np.cumsum(rewards)


# --- compute ------------------------------------------------------------
seeds = [[SEED, i] for i in range(RUNS)]
speed = {"no planning (n = 0)": (0, "random", "C3"), "n = 50, random": (50, "random", "C2"),
         f"yours: n = {N}, {ORDER}": (N, ORDER, "C0")}
change = {"Q-learning": (0, "random", 0.0, "C3"), f"Dyna-Q, n = {N}": (N, ORDER, 0.0, "C0"),
          f"Dyna-Q+, κ = {KAPPA}": (N, ORDER, KAPPA, "C6")}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["q", "dyna"], ["speed", "change"]], figsize=(10, 7), layout="constrained")
for key, n, order in [("q", 0, "random"), ("dyna", N, ORDER)]:
    agent = Dyna(MAZE, n, order, 0.0, np.random.default_rng(seeds[0]))
    successes = 0
    while successes < 2:                    # stop after the second success
        successes += agent.step()
    V = np.array([[max(agent.values((r, c))) for c in range(COLS)] for r in range(ROWS)])
    V[tuple(zip(*MAZE["walls"]))] = np.nan
    ax[key].imshow(V, vmin=0, vmax=1.5)
    ax[key].set_facecolor("0.6")
    for (r, c), v in np.ndenumerate(V):
        if v > 1e-6:
            a = int(np.argmax(agent.values((r, c))))
            ax[key].annotate("", (c + 0.35 * ((a == 1) - (a == 3)), r + 0.35 * ((a == 2) - (a == 0))),
                             (c - 0.35 * ((a == 1) - (a == 3)), r - 0.35 * ((a == 2) - (a == 0))),
                             arrowprops=dict(arrowstyle="->"))
    ax[key].text(0, 2, "start", ha="center", va="center", fontsize=8)
    ax[key].text(8, 0, "goal", ha="center", va="center", fontsize=8)
    ax[key].set(title=f"what is known after two successes (n = {n})", xticks=[], yticks=[])
    ax[key].grid(False)
print("steps per episode        2nd    5th   10th   all 50 together")
for name, (n, order, color) in speed.items():
    mean = np.mean([episode_lengths(n, order, s)[0] for s in seeds], 0)
    ax["speed"].plot(np.arange(1, EPISODES + 1), mean, color=color, label=name)
    print(f"{name:<22}{mean[1]:>6.0f}{mean[4]:>7.0f}{mean[9]:>7.0f}{mean.sum():>18.0f}")
ax["speed"].axhline(14, color="0.5", ls="--", lw=1)
ax["speed"].set(title="steps to the goal", xlabel="episode", ylim=(0, 400))
ax["speed"].legend()
print(f"goals reached            before the change   in all {STEPS} steps")
for name, (n, order, kappa, color) in change.items():
    mean = np.mean([goals_reached(n, order, kappa, s) for s in seeds], 0)
    ax["change"].plot(mean, color=color, label=name)
    print(f"{name:<22}{mean[CHANGE_AT - 1]:>18.0f}{mean[-1]:>21.0f}")
ax["change"].axvline(CHANGE_AT, color="0.5", ls="--", lw=1)
ax["change"].set(title="goals reached; the known route closes at the dashed line", xlabel="real steps")
ax["change"].legend()
plt.show()
