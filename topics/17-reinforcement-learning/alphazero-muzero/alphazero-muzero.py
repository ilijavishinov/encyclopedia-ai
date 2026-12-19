"""AlphaZero & MuZero learn the game "corner the queen" by playing against themselves.

Two players move one queen left, down or diagonally; whoever reaches the corner
wins. A network proposes moves, a tree search improves on them, and the network
learns from the search. MuZero searches in a world it has learned itself.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BOARD = 6              # board size
SIMULATIONS = 25       # simulations per move
PRIOR_WEIGHT = 1.5     # c in the PUCT rule
GAMES_ALPHAZERO = 480  # games of self-play
GAMES_MUZERO = 960
SEED = 0

PARALLEL = 16          # games played side by side
HIDDEN, LATENT, BATCH, UNROLL, MEMORY = 48, 32, 32, 3, 500

# --- the game: squares 0 (corner) ... BOARD² - 1 ----------------------------
SQUARES, REACH = BOARD**2, BOARD - 1
MOVES = 3 * REACH      # down, left, diagonal; 1 to REACH squares each
NEXT = np.full((SQUARES, MOVES), -1)                  # -1: illegal
for s in range(SQUARES):
    for a in range(MOVES):
        r, c, d = s // BOARD, s % BOARD, a % REACH + 1
        r, c = r - d * (a // REACH != 1), c - d * (a // REACH != 0)
        if r >= 0 and c >= 0:
            NEXT[s, a] = r * BOARD + c
TRUTH = np.full(SQUARES, -1.0)                        # the player to move at the corner has lost
for s in range(1, SQUARES):
    TRUTH[s] = max(-TRUTH[t] for t in NEXT[s] if t >= 0)
WINS = (NEXT >= 0) & (TRUTH[NEXT] == -1)              # winning moves
TEST = np.flatnonzero(TRUTH == 1)                     # squares with a winning move
row_col = np.eye(BOARD)
FEATURES = np.hstack([row_col[np.arange(SQUARES) // BOARD], row_col[np.arange(SQUARES) % BOARD]])


class Network:
    """ReLU network; gradients add up until adam() uses them."""

    def __init__(self, sizes, rng, last=1.0):
        self.p = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            self.p += [rng.normal(size=(a, b)) * np.sqrt(2 / a) * (last if i == len(sizes) - 2 else 1), np.zeros(b)]
        self.g, self.m, self.v = ([np.zeros_like(p) for p in self.p] for _ in range(3))
        self.t = 0

    def __call__(self, x):
        self.x = [x]
        for i in range(0, len(self.p), 2):
            x = x @ self.p[i] + self.p[i + 1]
            x = np.maximum(x, 0) if i < len(self.p) - 2 else x
            self.x.append(x)
        return x

    def backward(self, d, x):
        for i in reversed(range(len(self.p) // 2)):
            self.g[2 * i] += x[i].T @ d
            self.g[2 * i + 1] += d.sum(0)
            d = d @ self.p[2 * i].T
            d = d * (x[i] > 0) if i else d
        return d

    def adam(self, rate):
        self.t += 1
        for p, g, m, v in zip(self.p, self.g, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= rate * m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
            g[...] = 0


def softmax(logits, allowed=True):
    e = np.where(allowed, np.exp(logits - logits.max(-1, keepdims=True)), 0)
    return e / e.sum(-1, keepdims=True)


class Agent:
    def __init__(self, learned_rules, rng):
        self.mu, self.rng = learned_rules, rng
        if learned_rules:
            self.see = Network([2 * BOARD, LATENT], rng)                       # h: board -> private state
            self.imagine = Network([LATENT + MOVES, HIDDEN, LATENT], rng)      # g: state, move -> state
            self.judge = Network([LATENT, HIDDEN, MOVES + 1], rng, 0.1)        # f: state -> prior, value
        else:
            self.judge = Network([2 * BOARD, HIDDEN, HIDDEN, MOVES + 1], rng, 0.1)
        self.memory, self.log = [], []

    def state(self, squares):
        return np.tanh(self.see(FEATURES[squares])) if self.mu else FEATURES[squares]

    def glance(self):
        """Prior and value of the network alone, for every square."""
        out = self.judge(self.state(np.arange(SQUARES)))
        prior, value = np.zeros((SQUARES, MOVES)), np.tanh(out[:, -1])
        prior[1:] = softmax(out[1:, :-1], NEXT[1:] >= 0)
        return prior, value

    def search(self, start, noise=False):
        """One tree search per start square, all advancing together. Returns the visit counts."""
        G, g, prior, value = len(start), np.arange(len(start)), *self.glance()
        value[0] = -1.0
        N, W, P = (np.zeros((G, SIMULATIONS + 1, MOVES)) for _ in range(3))
        child = np.full((G, SIMULATIONS + 1, MOVES), -1)
        square = np.zeros((G, SIMULATIONS + 1), int)                           # used only with known rules
        latent = np.zeros((G, SIMULATIONS + 1, LATENT))                        # used only by MuZero
        square[:, 0], P[:, 0] = start, prior[start]
        if self.mu:
            latent[:, 0] = self.state(start)
        if noise:                                                              # so that self-play tries new moves
            d = self.rng.gamma(0.5, size=(G, MOVES)) * (NEXT[start] >= 0)
            P[:, 0] = 0.75 * P[:, 0] + 0.25 * d / d.sum(1, keepdims=True)
        for k in range(1, SIMULATIONS + 1):
            node, active, path = np.zeros(G, int), np.ones(G, bool), []
            while active.any():                                                # walk down with the PUCT rule
                n, p = N[g, node], P[g, node]
                score = W[g, node] / np.maximum(n, 1) + PRIOR_WEIGHT * p * np.sqrt(n.sum(1, keepdims=True) + 1) / (1 + n)
                a = np.where(p > 0, score, -np.inf).argmax(1)
                path.append((node, a, active))
                parent, move = (node, a) if len(path) == 1 else (np.where(active, node, parent), np.where(active, a, move))
                below = child[g, node, a]
                active = active & (below > 0) & (self.mu | (square[g, below] > 0))
                node = np.where(active, below, node)
            new = np.where(child[g, parent, move] < 0, k, child[g, parent, move])
            child[g, parent, move] = new
            if self.mu:                                                        # imagine the position
                latent[g, k] = np.tanh(self.imagine(np.hstack([latent[g, parent], np.eye(MOVES)[move]])))
                out = self.judge(latent[g, k])
                P[g, k], result = softmax(out[:, :-1]), np.tanh(out[:, -1])
            else:                                                              # look it up with the rules
                square[g, k] = NEXT[square[g, parent], move]
                P[g, k], result = prior[square[g, k]], value[square[g, k]]
            for node, a, used in reversed(path):                               # each step up: the other player's view
                result = np.where(used, -result, result)
                N[g[used], node[used], a[used]] += 1
                W[g[used], node[used], a[used]] += result[used]
        return N[:, 0]

    def self_play(self):
        square, ids = self.rng.integers(1, SQUARES, PARALLEL), np.arange(PARALLEL)
        games = [[] for _ in ids]
        while len(square):
            share = self.search(square, noise=True) / SIMULATIONS
            move = (share.cumsum(1) > self.rng.random((len(square), 1)) * 0.999999).argmax(1)
            for i, record in zip(ids, zip(square, share, move)):
                games[i].append(record)
            square = NEXT[square, move]
            square, ids = square[square > 0], ids[square > 0]
        self.memory = (self.memory + games)[-MEMORY:]

    def learn(self):
        picks = [self.memory[i] for i in self.rng.integers(len(self.memory), size=BATCH)]
        starts = [self.rng.integers(len(game)) for game in picks]
        states, caches, errors = [self.state([g[t][0] for g, t in zip(picks, starts)])], [], []
        first = self.see.x if self.mu else None
        for k in range(UNROLL + 1 if self.mu else 1):
            out, d = self.judge(states[k]), np.zeros((BATCH, MOVES + 1))
            move, v = self.rng.integers(MOVES, size=BATCH), np.tanh(out[:, -1])
            for j, (game, t) in enumerate(zip(picks, starts)):
                left = len(game) - t - k                                       # moves left in the game
                result = 1.0 if left % 2 else -1.0                             # the last mover wins
                if left > 0:
                    square, share, move[j] = game[t + k]
                    d[j, :-1] = softmax(out[j, :-1], self.mu | (NEXT[square] >= 0)) - share
                d[j, -1] = 2 * (v[j] - result) * (1 - v[j] ** 2)
            errors.append(self.judge.backward(d / BATCH / (UNROLL if k else 1), self.judge.x))
            if self.mu and k < UNROLL:
                states.append(np.tanh(self.imagine(np.hstack([states[k], np.eye(MOVES)[move]]))))
                caches.append(self.imagine.x)
        if not self.mu:
            return self.judge.adam(3e-3)
        d = errors[UNROLL]
        for k in reversed(range(UNROLL)):                                      # back through the imagined moves
            d = errors[k] + self.imagine.backward(d * (1 - states[k + 1] ** 2), caches[k])[:, :LATENT]
        self.see.backward(d * (1 - states[0] ** 2), first)
        for net in (self.see, self.imagine, self.judge):
            net.adam(6e-3)

    def grade(self):
        """Share of squares where a winning move is found: network alone, with search; squares rated correctly."""
        prior, value = self.glance()
        alone, searched = prior[TEST].argmax(1), self.search(TEST).argmax(1)
        return WINS[TEST, alone].mean(), WINS[TEST, searched].mean(), (np.sign(value[1:]) == TRUTH[1:]).mean()


# --- compute ------------------------------------------------------------
agents, snapshot = {}, None
for name, learned, games in [("AlphaZero", False, GAMES_ALPHAZERO), ("MuZero", True, GAMES_MUZERO)]:
    agent = agents[name] = Agent(learned, np.random.default_rng(SEED))
    agent.log.append((0, *agent.grade()))
    for played in range(PARALLEL, games + 1, PARALLEL):
        agent.self_play()
        for _ in range(32 if learned else 16):
            agent.learn()
        if played == PARALLEL and not learned:
            snapshot = agent.glance()[1]
        if played % (PARALLEL * (4 if learned else 1)) == 0:
            agent.log.append((played, *agent.grade()))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["early", "late", "mu"], ["curve"] * 3], figsize=(10, 7), layout="constrained")
for key, value, title in [("early", snapshot, f"AlphaZero after {PARALLEL} games"),
                          ("late", agents["AlphaZero"].glance()[1], f"AlphaZero after {GAMES_ALPHAZERO} games"),
                          ("mu", agents["MuZero"].glance()[1], f"MuZero after {GAMES_MUZERO} games")]:
    ax[key].imshow(value.reshape(BOARD, BOARD), origin="lower", cmap="RdBu", vmin=-1.3, vmax=1.3)
    lost = np.flatnonzero(TRUTH[1:] < 0) + 1
    ax[key].scatter(lost % BOARD, lost // BOARD, s=260, facecolors="none", edgecolors="k", linewidths=1.8)
    ax[key].text(0, 0, "win", ha="center", va="center")
    ax[key].set(title=title, xticks=[], yticks=[])
    ax[key].grid(False)
ax["mu"].set_xlabel("blue: I win, red: I lose, ring: truly lost")
chance = np.mean(WINS[TEST].sum(1) / (NEXT[TEST] >= 0).sum(1))
print(f"{'':<11}{'games':>6}{'network alone':>15}{'with search':>13}{'rated right':>13}")
for (name, agent), color in zip(agents.items(), ("C0", "C4")):
    log = np.array(agent.log)
    ax["curve"].plot(log[1:, 0], log[1:, 2], color=color, lw=2.5, label=f"{name}, with search")
    ax["curve"].plot(log[1:, 0], log[1:, 1], color=color, ls=":", lw=1.8, label=f"{name}, network alone")
    for row in (log[0], log[len(log) // 4], log[-1]):
        print(f"{name:<11}{row[0]:>6.0f}{row[1]:>15.0%}{row[2]:>13.0%}{row[3]:>13.0%}")
ax["curve"].axhline(chance, color="0.6", ls="--", lw=1.2, label="random moves")
ax["curve"].set(xscale="log", xlabel="games of self-play", ylim=(0, 1.04), title="how often a winning move is found")
ax["curve"].legend(loc="lower right")
plt.show()
