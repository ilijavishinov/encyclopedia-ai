"""Memory-augmented networks: a tiny Neural Turing Machine learns to copy.

A write head stores a sequence in a table of memory slots and a read head
recalls it. How the heads move is not programmed: 19 numbers are tuned by
gradient descent on short sequences, and the result also copies long ones.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ITEMS = 12           # length of the sequence shown, 1 to 23
LONGEST_TRAINING = 6  # training sequences have 1 to this many items
SHARPENING = True    # False: switch gamma off after training
KEY_STRENGTH = 20    # beta of the content look-up, 0 to 40
WRONG_BITS = 1       # wrong bits in the look-up key, 0 to 4
SEED = 3             # random start: some starts get stuck, for example 1 or 5

SLOTS, BITS, STEPS = 24, 8, 250
rng = np.random.default_rng(SEED)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def softplus(z):
    return np.log1p(np.exp(z))


def move(w, shift, gamma):
    """Shift the focus by -1, 0 or +1 slots (with some uncertainty), then sharpen it."""
    w = shift[..., :1] * np.roll(w, -1, -1) + shift[..., 1:2] * w + shift[..., 2:] * np.roll(w, 1, -1)
    w = np.maximum(w, 1e-30)**gamma
    return w / w.sum(-1, keepdims=True)


def run(p, items, sharpen=True):
    """Store the items, then recall them.

    p holds one or many 'programs' (last axis: 19 numbers), all run side by side.
    Returns the output scores and both heads' focus at every step.
    """
    moves = p[..., :16].reshape(*p.shape[:-1], 4, 4)  # 2 heads while storing, 2 while recalling
    shift = softmax(moves[..., :3])
    gamma = 1 + softplus(moves[..., 3:]) if sharpen else np.ones_like(moves[..., 3:])
    gate = 1 / (1 + np.exp(-p[..., 16:18]))           # how strongly to write in each phase
    memory = np.zeros((*p.shape[:-1], SLOTS, BITS))
    write = read = np.tile(np.eye(SLOTS)[0], (*p.shape[:-1], 1))
    outputs, heads = [], []
    for t in range(2 * len(items)):
        recall = int(t >= len(items))
        write = move(write, shift[..., 3 * recall, :], gamma[..., 3 * recall, :])
        read = move(read, shift[..., 1 + recall, :], gamma[..., 1 + recall, :])
        strength = (gate[..., recall, None] * write)[..., None]
        new = np.zeros(BITS) if recall else items[t]
        memory = memory * (1 - strength) + strength * new
        if recall:
            outputs.append(softplus(p[..., 18:]) * np.einsum("...s,...sb->...b", read, memory))
        heads.append((strength[..., 0], read))
    return np.stack(outputs, -2), heads


def loss(p, batch):
    return sum(np.logaddexp(0, -run(p, x)[0] * x).mean((-1, -2)) for x in batch) / len(batch)


def random_items(n):
    return rng.choice([-1.0, 1.0], (n, BITS))


# --- learn the program --------------------------------------------------
program = rng.normal(0, 0.5, 19)
program[[3, 7, 11, 15]], program[18] = 0, 1
m, v, history = np.zeros(19), np.zeros(19), []
for step in range(1, STEPS + 1):
    batch = [random_items(rng.integers(1, LONGEST_TRAINING + 1)) for _ in range(4)]
    nudged = program + 1e-5 * np.vstack([np.zeros(19), np.eye(19)])  # nudge each number to get its slope
    values = loss(nudged, batch)
    gradient = (values[1:] - values[0]) / 1e-5
    history.append(values[0])
    m += 0.1 * (gradient - m)
    v += 0.001 * (gradient**2 - v)
    program -= 0.05 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)

# --- test ---------------------------------------------------------------
items = random_items(ITEMS)
scores, heads = run(program, items, SHARPENING)
lengths = np.arange(1, SLOTS)
tests = [[random_items(n) for _ in range(6)] for n in lengths]
accuracy = np.array([np.mean([(run(program, x, SHARPENING)[0] * x > 0).mean() for x in group])
                     for group in tests])

wanted = min(4, ITEMS - 1)                            # content look-up: a damaged copy of one stored item
key = items[wanted].copy()
key[rng.permutation(BITS)[:WRONG_BITS]] *= -1
similarity = items @ key / (np.linalg.norm(items, axis=1) * np.linalg.norm(key))
found = softmax(KEY_STRENGTH * similarity)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["bits", "bits"], ["heads", "heads"], ["length", "moves"], ["key", "key"]],
                             figsize=(9, 9.5),
                             height_ratios=[0.7, 1.9, 1.2, 1], width_ratios=[1.35, 1], layout="constrained")
ax["bits"].imshow(np.vstack([items, np.tanh(scores / 2)]).T, cmap="Greys", vmin=-1, vmax=1, aspect="auto")
ax["bits"].set(title="left: input items (8 bits each)     right: recalled items", xticks=[], yticks=[])
write, read = (np.array([h[i] for h in heads]).T for i in (0, 1))
picture = 1 - np.sqrt(write)[..., None] * (1 - np.array([0.15, 0.49, 0.88]))
picture = picture * (1 - np.sqrt(read)[..., None] * (1 - np.array([0.96, 0.45, 0.19])))
ax["heads"].imshow(picture, aspect="auto", interpolation="nearest")
ax["heads"].set(title="where the heads look: write head blue, read head orange",
                xlabel="time step", ylabel="memory slot")
for key_name in ["bits", "heads"]:
    ax[key_name].axvline(ITEMS - 0.5, color="k", ls="--", lw=1)
ax["length"].axvspan(1, LONGEST_TRAINING, color="C2", alpha=0.15, label="lengths seen in training")
ax["length"].plot(lengths, accuracy, lw=2.5)
ax["length"].axhline(0.5, color="0.5", ls=":", label="guessing")
ax["length"].set(title="bits recalled correctly", xlabel="items in the sequence", ylim=(0, 1.05))
ax["length"].legend(loc="lower left")
learned = softmax(program[:16].reshape(4, 4)[:3, :3])
ax["moves"].imshow(learned, cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
for (i, j), value in np.ndenumerate(learned):
    ax["moves"].text(j, i, f"{value:.0%}", ha="center", va="center")
ax["moves"].set(title="learned moves", xticks=range(3), xticklabels=["up", "stay", "down"], yticks=range(3),
                yticklabels=["write, storing", "read, storing", "read, recalling"])
ax["key"].bar(np.arange(ITEMS) + 1, found, color=["C2" if i == wanted else "C0" for i in range(ITEMS)])
ax["key"].set(title=f"look-up by content: item {wanted + 1} with {WRONG_BITS} wrong bit(s), "
                    f"key strength {KEY_STRENGTH}",
              xlabel="stored item", ylabel="weight", ylim=(0, 1.02))
for name in ["bits", "heads", "moves"]:
    ax[name].grid(False)

print(f"training loss      {history[0]:.3f} at the start, {history[-1]:.3f} at the end")
print("bits correct       " + ", ".join(f"{accuracy[n - 1]:.0%} at length {n}" for n in (6, 12, 20)))
print(f"sharpening gamma   write head {1 + softplus(program[3]):.1f}, "
      f"read head {1 + softplus(program[11]):.1f}")
print(f"look-up            {found[wanted]:.1%} of the weight on the right item")
plt.show()
