"""Medusa, EAGLE & lookahead decoding.

Builds trees of guesses for a tiny language model from three different sources
and computes how many tokens one pass yields and how much faster writing gets.
"""
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SOURCE = "medusa"          # medusa, eagle or lookahead
SHAPE = "tree"             # tree or line
GUESSES = 12               # guessed tokens per pass, 1 to 32
TEMPERATURE = 0.7
COST = 0.01                # extra time per guess, as a share of a normal pass
SEED = 1

NOISE, LEVELS = 0.15, 8    # blur of both guessers, deepest level of a tree
FOLLOWERS = {              # the big model: how often each word follows (in percent)
    "the": {"cat": 30, "dog": 26, "house": 26, "mat": 18},
    "a": {"cat": 35, "dog": 35, "house": 20, "mat": 10},
    "cat": {"sat": 42, "ran": 24, "slept": 24, "and": 10},
    "dog": {"ran": 42, "slept": 24, "sat": 20, "and": 14},
    "mat": {".": 60, "and": 40},
    "house": {".": 55, "and": 35, "then": 10},
    "sat": {"on": 75, ".": 15, "and": 10},
    "ran": {"to": 72, ".": 14, "and": 14},
    "slept": {"on": 52, ".": 30, "and": 18},
    "on": {"the": 72, "a": 28},
    "to": {"the": 76, "a": 24},
    "and": {"the": 42, "then": 26, "a": 14, "ran": 7, "slept": 7, "sat": 4},
    "then": {"the": 48, "a": 20, "ran": 13, "slept": 11, "sat": 8},
    ".": {"the": 50, "a": 25, "then": 25},
}
WORDS = list(FOLLOWERS)
P = np.array([[FOLLOWERS[v].get(w, 0.15) for w in WORDS] for v in WORDS]) ** (1 / TEMPERATURE)
P /= P.sum(1, keepdims=True)                              # P[i, j] = probability that word j follows word i

# Medusa's head number j knows the distribution of the word j steps ahead, but not the words in between
heads = [(1 - NOISE) * np.linalg.matrix_power(P, j) + NOISE / len(WORDS) for j in range(1, LEVELS + 1)]
rng = np.random.default_rng(SEED)


def walk(word, steps):
    for _ in range(steps):
        word = rng.choice(len(WORDS), p=P[word])
        yield word


# lookahead: word sequences seen so far
pool = [[tuple(walk(w, 3)) for _ in range(40)] for w in range(len(WORDS))]


@lru_cache(None)
def build(root, n, source, shape):
    """A list of nodes (word, parent, level, true probability of being reached). Node 0 is the confirmed word."""
    nodes = [(root, -1, 0, 1.0)]

    def add(word, parent):
        nodes.append((word, parent, nodes[parent][2] + 1, nodes[parent][3] * P[nodes[parent][0], word]))
        return len(nodes) - 1

    if source == "lookahead":
        for sequence in pool[root][:1 if shape == "line" else None]:
            at = 0
            for word in sequence:
                child = next((i for i, v in enumerate(nodes) if v[1] == at and v[0] == word), None)
                if child is None:
                    if len(nodes) > n:
                        return nodes
                    child = add(word, at)
                at = child
        return nodes

    candidates = {}  # (parent, word) -> how good the guesser thinks it is

    def open_node(i, belief):
        word, _, level, _ = nodes[i]
        if level < LEVELS:
            # EAGLE sees its own last guess
            guess = heads[level][root] if source == "medusa" else heads[0][word]
            candidates.update({(i, w): belief * g for w, g in enumerate(guess)})

    open_node(0, 1.0)
    while len(nodes) <= n and candidates:                  # always add the most promising candidate
        parent, word = max(candidates, key=candidates.get)
        belief = candidates.pop((parent, word))
        if shape == "line":
            candidates.clear()
        open_node(add(word, parent), belief)
    return nodes


@lru_cache(None)
def tokens_per_pass(n, source, shape):
    """Average over the words at which passes start. Returns also the average depth of the trees."""
    trees = [build(w, n, source, shape) for w in range(len(WORDS))]
    start = np.zeros((len(WORDS), len(WORDS)))           # from the start of one pass to the start of the next
    for w, tree in enumerate(trees):
        for i, (word, _, _, reach) in enumerate(tree):
            miss = P[word].copy()
            miss[[v[0] for v in tree if v[1] == i]] = 0    # the model's own word is one that was not guessed
            start[w] += reach * miss
    share = np.linalg.matrix_power(start, 100)[0]
    return share @ [sum(v[3] for v in t) for t in trees], share @ [max(v[2] for v in t) for t in trees]


def speed_up(n, source, shape):
    tokens, depth = tokens_per_pass(n, source, shape)
    drafting = {"medusa": 0.02, "eagle": 0.03 * depth, "lookahead": 12 * COST}[source]
    return tokens / (1 + COST * n + drafting)


# --- compute ------------------------------------------------------------
tree = build(WORDS.index("the"), GUESSES, SOURCE, SHAPE)
children = {i: [j for j, v in enumerate(tree) if v[1] == i] for i in range(len(tree))}
rows, order = {}, []


def place(i, top):
    """Give every node a vertical position: the middle of its branch. Returns the height of the branch."""
    order.append(i)
    height = sum_heights = 0
    for j in sorted(children[i], key=lambda j: -tree[j][3]):
        sum_heights += place(j, top + sum_heights)
    height = max(sum_heights, 1)
    rows[i] = top + height / 2
    return height


place(0, 0)
mask = np.zeros((len(tree), len(tree)))
for row, i in enumerate(order):
    while i >= 0:                                          # a guess sees itself and its ancestors
        mask[row, order.index(i)] = 1
        i = tree[i][1]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tree", "tree"], ["mask", "speed"]], figsize=(9, 8), height_ratios=[1.2, 1],
                             layout="constrained")
for i, (word, parent, level, reach) in enumerate(tree):
    if i:
        ax["tree"].plot([tree[parent][2] + 0.2, level - 0.2], [rows[parent], rows[i]], color="0.6",
                        lw=0.6 + 6 * reach)
    ax["tree"].text(level, rows[i], WORDS[word] + (f" {reach:.0%}" if i else ""), ha="center", va="center",
                    fontsize=8.5, bbox=dict(boxstyle="round", fc="white", ec="C0" if i else "k"))
ax["tree"].set(title=f"{SOURCE}, {GUESSES} guesses after “the”, with the chance that each is reached",
               xlabel="level", xlim=(-0.4, max(v[2] for v in tree) + 0.5), yticks=[])
ax["tree"].invert_yaxis()
ax["tree"].grid(False)
ax["mask"].imshow(mask, vmin=0, vmax=1.4)
ax["mask"].set(title="attention mask: a guess sees its own branch", xlabel="looks at", ylabel="guess")
ax["mask"].grid(False)
n = np.arange(1, 33)
for source, color in [("medusa", "C1"), ("eagle", "C0"), ("lookahead", "C6")]:
    ax["speed"].plot(n, [speed_up(k, source, "tree") for k in n], color=color, label=f"{source}, tree")
    if source == SOURCE:
        ax["speed"].plot(n, [speed_up(k, source, "line") for k in n], "--", color=color,
                         label=f"{source}, one line")
ax["speed"].axhline(1, color="k", ls=":")
ax["speed"].plot(GUESSES, speed_up(GUESSES, SOURCE, SHAPE), "ko")
ax["speed"].set(title="speed-up", xlabel="guesses per pass", ylabel="times normal decoding", ylim=(0, None))
ax["speed"].legend()

for shape in ("tree", "line"):
    for source in ("medusa", "eagle", "lookahead"):
        print(f"{source:<10}{shape}  {tokens_per_pass(GUESSES, source, shape)[0]:.2f} tokens per pass, "
              f"speed-up {speed_up(GUESSES, source, shape):.2f}")
plt.show()
