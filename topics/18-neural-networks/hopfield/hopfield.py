"""Hopfield networks: a memory that repairs damaged pictures.

Stores six letters in the connections between 100 neurons, damages one of them
and lets the network roll downhill in energy until it settles in a memory.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LETTER = "A"           # A, C, H, L, T, X
CORRUPTION = 0.25      # fraction of pixels flipped (0 to 0.6)
EXTRA_PATTERNS = 0     # random patterns stored on top of the six letters (0 to 30)
RULE = "classic"       # classic (one neuron at a time), modern (softmax over all memories)
BETA = 8               # sharpness of the softmax in the modern rule
SEED = 0

LETTERS = {            # 10 x 10 pixels, rows separated by spaces
    "A": "....##.... ...####... ..##..##.. .##....##. .##....##. "
         ".########. .##....##. .##....##. .##....##. ..........",
    "C": "..######.. .##....##. ##........ ##........ ##........ "
         "##........ ##........ .##....##. ..######.. ..........",
    "H": "##......## ##......## ##......## ##......## ########## "
         "##......## ##......## ##......## ##......## ..........",
    "L": "##........ ##........ ##........ ##........ ##........ "
         "##........ ##........ ##........ #########. #########.",
    "T": "########## ########## ....##.... ....##.... ....##.... "
         "....##.... ....##.... ....##.... ....##.... ..........",
    "X": "##......## .##....##. ..##..##.. ...####... ....##.... "
         "...####... ..##..##.. .##....##. ##......## ..........",
}
N = 100                # neurons, one per pixel
rng = np.random.default_rng(SEED)


def hebbian_weights(patterns):
    """Neurons that agree in a memory get a positive connection, others a negative one."""
    W = patterns.T @ patterns / N
    np.fill_diagonal(W, 0)
    return W


def damage(pattern):
    return np.where(rng.random(N) < CORRUPTION, -pattern, pattern)


def energy(s):
    return -0.5 * s @ W @ s


def recall_classic(s, updates=800):
    """Random neurons, one after the other, follow the weighted vote of all others."""
    s, path = s.copy(), [energy(s)]
    for step in range(1, updates + 1):
        i = rng.integers(N)
        s[i] = 1 if W[i] @ s >= 0 else -1
        if step % 10 == 0:
            path.append(energy(s))
    return s, path


def recall_modern(s, updates=5):
    """Attention: compare the state with every memory, then average the memories with softmax weights."""
    path = [energy(s)]
    for _ in range(updates):
        similarity = BETA * memories @ s / N
        weights = np.exp(similarity - similarity.max())
        s = np.where(weights @ memories / weights.sum() >= 0, 1, -1)
        path.append(energy(s))
    return s, path


# --- store, damage, recall ----------------------------------------------
letters = np.array([[1 if c == "#" else -1 for c in p.replace(" ", "")] for p in LETTERS.values()])
memories = np.vstack([letters, rng.choice([-1, 1], (EXTRA_PATTERNS, N))])
W = hebbian_weights(memories)
recall = recall_modern if RULE == "modern" else recall_classic

target = letters[list(LETTERS).index(LETTER)]
damaged = damage(target)
final, path = recall(damaged)
overlaps = letters @ final / N
best = abs(overlaps).argmax()

# one run is luck: how often does it work?
repaired = [np.array_equal(recall(damage(target))[0], target) for _ in range(100)]

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7.5), layout="constrained")
top, middle, bottom = fig.subfigures(3, 1, height_ratios=[0.8, 1.6, 1])
for ax, name, picture in zip(top.subplots(1, 6), LETTERS, letters):
    ax.imshow(picture.reshape(10, 10), cmap="Greys")
    ax.set(xlabel=f"memory {name}", xticks=[], yticks=[])
before, after, bars = middle.subplots(1, 3)
for ax, state, title in [(before, damaged, f"start: {LETTER} with {(damaged != target).mean():.0%} flipped"),
                         (after, final, "after recall")]:
    ax.imshow(state.reshape(10, 10), cmap="Greys")
    ax.set(title=title, xticks=[], yticks=[])
bars.barh(list(LETTERS), overlaps, color=["C0" if o >= 0 else "C1" for o in overlaps])
bars.axvline(0, color="k", lw=0.8)
bars.invert_yaxis()
bars.set(title="overlap of the final state", xlim=(-1.05, 1.05), xlabel="1 = identical, -1 = inverse")
curve = bottom.subplots()
curve.plot(np.arange(len(path)) * (1 if RULE == "modern" else 10), path, ".-")
curve.set(title="energy during recall", ylabel="energy")
curve.set_xlabel("update of all neurons" if RULE == "modern" else "single-neuron updates")

print(f"stored patterns      {len(memories)}, P / N = {len(memories) / N:.2f} (limit about 0.14)")
print(f"overlap with {LETTER}       {target @ damaged / N:.2f} -> {target @ final / N:.2f}")
print(f"closest memory       {'inverse of ' if overlaps[best] < 0 else ''}{list(LETTERS)[best]}")
print(f"energy               {path[0]:.2f} -> {path[-1]:.2f}")
print(f"perfectly repaired   {np.mean(repaired):.0%} of 100 other damaged copies")
plt.show()
