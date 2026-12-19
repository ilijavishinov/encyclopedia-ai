"""Titans: a neural memory that learns while it reads.

A small network is trained, token by token and at test time, to map keys to values.
Compares what it remembers with a short attention window, and records its surprise.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MEMORY = "deep"          # deep (two-layer network), linear (one matrix)
LEARNING_RATE = 0.08     # strength of one write
MOMENTUM = 0.5           # how much of the past surprise carries over to the next token
FORGETTING = 0.002       # fraction of the memory that fades per token
NEW_CHAPTER = 0          # token at which all facts change (0 = never)
TOKENS = 400
WINDOW = 20              # tokens that attention can still see
SEED = 2
HIDDEN = 48


def facts(key, chapter):
    """The true value that belongs to a key. Chapter 2 tells a different story."""
    if chapter == 1:
        return 0.8 * np.sin(3 * key) + 0.25 * np.sin(9 * key)
    return -0.6 * np.cos(4 * key) + 0.3 * key


rng = np.random.default_rng(SEED)
slope = rng.choice([-1, 1], HIDDEN) * rng.uniform(6, 18, HIDDEN)
if MEMORY == "deep":
    centre = np.linspace(-1.1, 1.1, HIDDEN)               # where on the key axis each unit switches
    weights = [slope, -slope * centre, rng.normal(0, 0.01, HIDDEN)]
else:
    weights = [np.zeros(2)]


def read(key):
    key = np.atleast_1d(key)
    if MEMORY == "deep":
        return np.tanh(np.outer(key, weights[0]) + weights[1]) @ weights[2] / HIDDEN**0.5
    return weights[0][0] * key + weights[0][1]


def surprise(key, value):
    """Gradient of the squared error with respect to all memory weights."""
    e = 2 * (read(key)[0] - value)
    if MEMORY == "linear":
        return [np.array([e * key, e])]
    h = np.tanh(key * weights[0] + weights[1])
    inner = e * weights[2] * (1 - h**2) / HIDDEN**0.5
    return [inner * key, inner, e * h / HIDDEN**0.5]


# --- read the text: the keys drift from topic to topic, one round takes 80 tokens ---
t = np.arange(TOKENS)
keys = -1 + 2 * (t % 80) / 79 + rng.normal(0, 0.02, TOKENS)
chapter = np.where((NEW_CHAPTER > 0) & (t >= NEW_CHAPTER), 2, 1)
values = np.array([facts(k, c) for k, c in zip(keys, chapter)]) + rng.normal(0, 0.03, TOKENS)
step = [np.zeros_like(w) for w in weights]
size = []
for key, value in zip(keys, values):
    grad = surprise(key, value)
    size.append(np.sqrt(sum((g**2).sum() for g in grad)))
    weights[-1] *= 1 - FORGETTING
    for w, s, g in zip(weights, step, grad):
        s[:] = MOMENTUM * s - (1 - MOMENTUM) * LEARNING_RATE * g     # past surprise + new surprise
        w += s

# --- ask about everything ------------------------------------------------
ask = np.linspace(-1, 1, 201)
truth = facts(ask, chapter[-1])
memory = read(ask)
near = np.exp(-((ask[:, None] - keys[-WINDOW:]) / 0.05) ** 2 / 2)            # attention over the window only
attention = near @ values[-WINDOW:] / (near.sum(1) + 1e-12)
trust = near.max(1)                                                         # is the key in the window at all?
both = trust * attention + (1 - trust) * memory
old = trust < 0.1
print(f"share of keys no longer in the window: {old.mean():.0%}")
for name, answer in [("attention window", attention), ("neural memory", memory), ("both, gated", both)]:
    error = (answer - truth) ** 2
    print(f"{name:<18} error on recent keys {error[~old].mean():.3f}   on old keys {error[old].mean():.3f}")

fig, ax = plt.subplots(2, 1, figsize=(9, 6.6), layout="constrained", height_ratios=[1.6, 1])
ax[0].scatter(keys[:-WINDOW], values[:-WINDOW], s=10, color="0.75", label="read earlier")
ax[0].scatter(keys[-WINDOW:], values[-WINDOW:], s=16, color="C1", label=f"last {WINDOW} tokens")
ax[0].plot(ask, attention, "--", color="C1", label="attention window alone")
ax[0].plot(ask, memory, color="C0", lw=2.5, label="neural memory")
ax[0].set(title="what is the value of this key?", xlabel="key", ylabel="value", ylim=(-1.5, 1.5))
ax[0].legend(ncols=2)
ax[1].plot(size, color="C0")
if NEW_CHAPTER:
    ax[1].axvline(NEW_CHAPTER, color="C7", ls="--")
ax[1].set(title="surprise: size of the gradient at every token", xlabel="token", ylim=(0, None))
plt.show()
