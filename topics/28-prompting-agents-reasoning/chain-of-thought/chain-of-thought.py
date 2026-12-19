"""Chain of thought: write the steps, then the answer.

Two small neural networks play the shell game: a ball lies under one of five cups and pairs of cups
are swapped. One network must name the final cup at once; the other writes down every swap.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SWAPS = 5          # swaps in the game that is drawn, 1 to 8
SLIP = 0.0         # chance that a written step goes wrong
WIDTH = 48         # hidden neurons of the direct network
GAMES = 60_000     # training games
SEED = 1

CUPS, LONGEST, BATCH = 5, 8, 32
PAIRS = np.array([(a, b) for a in range(CUPS) for b in range(a + 1, CUPS)])
# AFTER[p, s] = where the ball is after swap s if it was at p
AFTER = np.array([[b if p == a else a if p == b else p for a, b in PAIRS] for p in range(CUPS)])
rng = np.random.default_rng(SEED)


def new_games(n):
    """Start cup, number of swaps, swaps, and the true position after every swap."""
    swaps = rng.integers(len(PAIRS), size=(n, LONGEST))
    positions = np.zeros((n, LONGEST + 1), int)
    positions[:, 0] = rng.integers(CUPS, size=n)
    for t in range(LONGEST):
        positions[:, t + 1] = AFTER[positions[:, t], swaps[:, t]]
    return rng.integers(1, LONGEST + 1, n), swaps, positions


def one_hot(i, size):
    return np.eye(size)[i]


def whole_game(start, swaps, length):
    """Input of the direct network: the start and all swaps at once, unused places are zero."""
    used = np.arange(LONGEST) < length[:, None]
    all_swaps = one_hot(swaps, len(PAIRS)) * used[..., None]
    return np.c_[one_hot(start, CUPS), all_swaps.reshape(len(start), -1)]


def one_step(position, swap):
    return np.c_[one_hot(position, CUPS), one_hot(swap, len(PAIRS))]


class Network:
    """One hidden ReLU layer and a softmax, trained with Adam."""

    def __init__(self, inputs, hidden):
        self.p = [rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)), np.zeros(hidden),
                  rng.normal(0, np.sqrt(1 / hidden), (hidden, CUPS)), np.zeros(CUPS)]
        self.m, self.v, self.t = [np.zeros_like(q) for q in self.p], [np.zeros_like(q) for q in self.p], 0

    def forward(self, x):
        self.h = np.maximum(x @ self.p[0] + self.p[1], 0)
        z = self.h @ self.p[2] + self.p[3]
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def train(self, x, y, lr=0.004):
        error = (self.forward(x) - one_hot(y, CUPS)) / len(y)
        back = (error @ self.p[2].T) * (self.h > 0)
        self.t += 1
        gradients = [x.T @ back, back.sum(0), self.h.T @ error, error.sum(0)]
        for q, g, m, v in zip(self.p, gradients, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            q -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def write_steps(start, swaps, slip):
    """The step network reads its own last sentence and the next swap."""
    table = stepper.forward(one_step(*np.divmod(np.arange(CUPS * len(PAIRS)), len(PAIRS)))).argmax(1)
    said = [start]
    for t in range(swaps.shape[1]):
        p = table[said[-1] * len(PAIRS) + swaps[:, t]]
        wrong = rng.random(len(p)) < slip
        said.append(np.where(wrong, (p + rng.integers(1, CUPS, len(p))) % CUPS, p))
    return np.array(said).T


# --- train both on the same games ---------------------------------------
direct, stepper = Network(CUPS + LONGEST * len(PAIRS), WIDTH), Network(CUPS + len(PAIRS), 24)
test_length, test_swaps, test_positions = new_games(2000)
lengths = np.arange(1, LONGEST + 1)


def direct_accuracy():
    return [np.mean(direct.forward(whole_game(test_positions[:, 0], test_swaps, np.full(2000, n))).argmax(1)
                    == test_positions[:, n]) for n in lengths]


snapshots = {}
for batch in range(1, GAMES // BATCH + 1):
    length, swaps, positions = new_games(BATCH)
    direct.train(whole_game(positions[:, 0], swaps, length), positions[np.arange(BATCH), length])
    used = np.arange(LONGEST) < length[:, None]
    stepper.train(one_step(positions[:, :-1][used], swaps[used]), positions[:, 1:][used])
    if batch == min(300, GAMES // BATCH) or batch == GAMES // BATCH:
        snapshots[batch * BATCH] = direct_accuracy()
said = write_steps(test_positions[:, 0], test_swaps, SLIP)
chain = (said == test_positions)[:, 1:].mean(0)
formula = 1 / CUPS + (1 - 1 / CUPS) * (1 - CUPS * SLIP / (CUPS - 1)) ** lengths

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["game", "guess"], ["accuracy", "accuracy"]], figsize=(9, 7),
                             width_ratios=[4, 1], layout="constrained")
for cup in range(CUPS):
    way = [cup]
    for s in test_swaps[0, :SWAPS]:
        way.append(AFTER[way[-1], s])
    ball = cup == test_positions[0, 0]
    ax["game"].plot(np.arange(2 * SWAPS + 2) / 2 - 0.25, np.repeat(way, 2), color="C2" if ball else "0.6",
                    lw=6 if ball else 1.2, alpha=0.6, label="the ball" if ball else None)
ax["game"].plot(said[0, :SWAPS + 1], "o", color="C0", label="written by the step network")
for t, s in enumerate(test_swaps[0, :SWAPS]):
    ax["game"].text(t + 0.5, -0.5, f"{PAIRS[s][0] + 1}↔{PAIRS[s][1] + 1}", ha="center")
names = [f"cup {c + 1}" for c in range(CUPS)]
ax["game"].set(title="one game", xlabel="after swap", yticks=range(CUPS), yticklabels=names, ylim=(5.2, -0.9))
ax["game"].legend(loc="lower center", ncols=2)
guess = direct.forward(whole_game(test_positions[:1, 0], test_swaps[:1], np.array([SWAPS])))[0]
ax["guess"].barh(range(CUPS), guess, color="C1")
ax["guess"].set(title="direct network", xlabel="probability", xlim=(0, 1), yticks=[], ylim=(5.2, -0.9))
ax["accuracy"].plot(lengths, chain, "o-", color="C0", label="step by step")
for (games, acc), style in zip(snapshots.items(), [":", "-"] if len(snapshots) > 1 else ["-"]):
    ax["accuracy"].plot(lengths, acc, "o" + style, color="C1", label=f"direct, after {games:,} games")
ax["accuracy"].plot(lengths, formula, "k--", lw=1, label="formula for the chain")
ax["accuracy"].axhline(1 / CUPS, color="0.6", ls=":", label="guessing")
ax["accuracy"].set(xlabel="number of swaps", ylabel="right answers", ylim=(0, 1.05))
ax["accuracy"].legend()

print("swaps          " + "".join(f"{n:6d}" for n in lengths))
print("step by step   " + "".join(f"{a:6.0%}" for a in chain))
print("formula        " + "".join(f"{a:6.0%}" for a in formula))
for games, acc in snapshots.items():
    print(f"direct, {games:>6,} " + "".join(f"{a:6.0%}" for a in acc))
plt.show()
