"""Latent reasoning: search a network of words inside one vector, or in writing?

"Every A is a B, every B is a C ...": which of two words can be reached from the start? The latent thinker
keeps ALL reached words as a sum in one hidden state. The written thinker names one word after the other.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HIDDEN_SIZE = 128     # numbers in the hidden state
WORDS_PER_LEVEL = 4   # parallel branches
LOOPS = 10            # latent steps
WRITTEN_STEPS = 24    # words that the written thinker may name
NETWORKS = 300
SEED = 4

LEVELS, ARROWS = 6, 2
rng = np.random.default_rng(SEED)
W = WORDS_PER_LEVEL


def word(level, family, j):
    """Number of a word. Family 0 starts at the start word (0), family 1 at another one (1)."""
    return family if level == 0 else 2 + (2 * (level - 1) + family) * W + j


def make_network():
    """Arrows as a matrix. Family 1 sometimes points into family 0, never the other way round."""
    arrows = np.zeros((2 + 2 * LEVELS * W,) * 2, bool)
    for level in range(LEVELS):
        for family in (0, 1):
            for j in range(W if level else 1):
                v = word(level, family, j)
                for t in rng.choice(W, min(ARROWS, W), replace=False):
                    arrows[v, word(level + 1, family, t)] = True
                if family and rng.random() < 0.25:
                    arrows[v, word(level + 1, 0, rng.integers(W))] = True
    return arrows


def latent(arrows, size, loops):
    """One loop: read all words out of h, follow all arrows at once, write the new words into one h."""
    directions = rng.choice([-1, 1], (len(arrows), size)) / np.sqrt(size)
    ends = ~arrows.any(1)                                # words without arrows stay in the thought
    h, readings = directions[0], []
    for _ in range(loops + 1):
        reading = directions @ h                         # about 1 = in the thought, 0 = not, plus noise
        readings.append(reading)
        present = np.clip((reading - 0.3) / 0.4, 0, 1)   # weak signals count as 0, strong ones as 1
        new = np.maximum((present[:, None] * arrows).max(0), present * ends)
        h = new @ directions                             # superposition: a sum of directions
    return np.array(readings)


def written(arrows):
    """Order in which words are named: follow one path, go back when it ends."""
    order, stack, seen = [], [0], {0}
    while stack:
        v = stack[-1]
        if v not in order:
            order.append(v)
        open_words = [w for w in np.flatnonzero(arrows[v]) if w not in seen]
        if open_words:
            w = rng.choice(open_words)
            seen.add(w)
            stack.append(w)
        else:
            stack.pop()
    return order


# --- compute ------------------------------------------------------------
sizes = sorted({16, 32, 64, 128, 256, HIDDEN_SIZE})
right, found_after = {s: np.zeros(LOOPS + 1) for s in sizes}, []
for n in range(NETWORKS):
    arrows = make_network()
    order = written(arrows)
    good = rng.choice([w for w in order if w >= word(LEVELS, 0, 0)])
    bad = word(LEVELS, 1, rng.integers(W))
    found_after.append(order.index(good))
    for s in sizes:
        readings = latent(arrows, s, LOOPS)
        right[s] += (readings[:, good] > readings[:, bad]) / NETWORKS
        if n == 0 and s == HIDDEN_SIZE:
            example, reached = readings, np.isin(np.arange(len(arrows)), order)
steps = np.arange(WRITTEN_STEPS + 1)
by_writing = np.array([np.mean(np.where(np.array(found_after) <= t, 1, 0.5)) for t in steps])  # else: guess

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
picture = ax[0].imshow(example, cmap="RdBu", vmin=-1.3, vmax=1.3, aspect="auto")
ax[0].set(title="one network: how strongly is each word in h?", ylabel="loop",
          xlabel="word, from level 0 to level 6\n(ticks: words that can be reached)",
          xticks=np.flatnonzero(reached), xticklabels=[])
ax[0].grid(False)
fig.colorbar(picture, ax=ax[0], shrink=0.8)

ax[1].plot(right[HIDDEN_SIZE], "o-", ms=4, color="C0", label=f"latent, {HIDDEN_SIZE} numbers")
ax[1].plot(steps, by_writing, color="C1", label="written, may go back")
ax[1].axhline(0.5, color="0.5", ls=":", label="guessing")
ax[1].set(title="accuracy against steps", xlabel="steps of thinking", ylabel="right answers",
          ylim=(0.35, 1.03))
ax[1].legend()

for t, color in ((LEVELS, "C0"), (LOOPS, "C6")):
    if t <= LOOPS:
        ax[2].plot(sizes, [right[s][t] for s in sizes], "o-", color=color, label=f"after {t} loops")
ax[2].set_xscale("log", base=2)
ax[2].axhline(0.5, color="0.5", ls=":")
ax[2].set(title="several ideas need room", xlabel="numbers in the hidden state", ylim=(0.35, 1.03))
ax[2].legend()

mine = right[HIDDEN_SIZE]
best = int(mine.argmax())
print(f"{NETWORKS} networks, {W} words per level, hidden state of {HIDDEN_SIZE} numbers")
print(f"latent : {mine[best]:.0%} right after {best} loops, {mine[-1]:.0%} after {LOOPS}")
for t in (6, 10, 15):
    if t <= WRITTEN_STEPS:
        print(f"written: {by_writing[t]:.0%} right after {t} words")
t = min(LEVELS, LOOPS)
print(f"latent, {t} loops, by size:", {s: f"{right[s][t]:.0%}" for s in sizes})
plt.show()
