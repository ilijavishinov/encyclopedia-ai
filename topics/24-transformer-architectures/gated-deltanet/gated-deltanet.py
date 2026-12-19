"""DeltaNet and Gated DeltaNet: a memory that can correct itself.

Streams key-value pairs into three fixed-size memory matrices (add only, delta rule,
gated delta rule) and measures how well each one recalls the current value of every key.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KEYS = 10       # distinct keys in the stream
UPDATE = 0.3    # probability that a write gives an earlier key a new value
BETA = 1.0      # write strength, 0.1 to 1
ALPHA = 0.97    # gate of Gated DeltaNet, 0.8 to 1 (1 = no forgetting)
SEED = 1
D = 32          # key and value dimension: room for about 32 separate keys
STEPS = 400

NAMES = ["linear attention", "DeltaNet", "Gated DeltaNet"]
COLORS = ["C3", "C0", "C2"]
rng = np.random.default_rng(SEED)


def recall_error(S, keys, values, rescale=False):
    """Mean relative distance between what the memory answers and the current value."""
    answer = keys @ S.T                       # row i = S @ key i
    if rescale:                               # the best possible scale per answer, to be fair to "add only"
        answer = answer * (answer * values).sum(1, keepdims=True) / (answer**2).sum(1, keepdims=True)
    return np.mean(np.linalg.norm(answer - values, axis=1) / np.linalg.norm(values, axis=1))


def run():
    """Stream STEPS pairs. Returns the three memories and their recall errors after every step."""
    keys = rng.normal(size=(KEYS, D))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    values = rng.normal(size=(KEYS, D))       # the truth: the value each key has right now
    linear, delta, gated = np.zeros((3, D, D))
    seen, errors = [], []
    for _ in range(STEPS):
        if seen and rng.random() < UPDATE:    # a fact changes
            i = rng.choice(seen)
            values[i] = rng.normal(size=D)
        else:                                 # a (possibly known) fact is written
            i = rng.integers(KEYS)
            if i not in seen:
                seen.append(i)
        k, v = keys[i], values[i]

        linear = linear + np.outer(v, k)                           # add, never remove
        delta = delta + BETA * np.outer(v - delta @ k, k)          # write only the correction
        faded = ALPHA * gated                                      # fade the whole board first
        gated = faded + BETA * np.outer(v - faded @ k, k)

        errors.append([recall_error(linear, keys[seen], values[seen], rescale=True),
                       recall_error(delta, keys[seen], values[seen]),
                       recall_error(gated, keys[seen], values[seen])])
    return [linear, delta, gated], np.array(errors)


# --- compute ------------------------------------------------------------
memories, errors = run()
repeats = np.array([run()[1][-1] for _ in range(20)])              # how typical is this stream?

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["error"] * 3, [0, 1, 2]], figsize=(9, 7), height_ratios=[1.3, 1],
                             layout="constrained")
for name, color, e in zip(NAMES, COLORS, errors.T):
    label = name + (" (add only, readout rescaled)" if name == NAMES[0] else "")
    ax["error"].plot(np.arange(1, STEPS + 1), np.minimum(e, 1.6), color=color, label=label)
ax["error"].axhline(1, color="0.6", ls="--", label="100% = knowing nothing")
ax["error"].set(title=f"recall error over all keys written so far ({KEYS} keys in {D} dimensions)",
                xlabel="tokens streamed", ylabel="relative error", xlim=(0, STEPS), ylim=(0, None))
ax["error"].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
ax["error"].legend(ncols=2, loc="best")
for i, (name, S) in enumerate(zip(NAMES, memories)):
    ax[i].imshow(S, cmap="RdBu_r", vmin=-abs(S).max(), vmax=abs(S).max())
    ax[i].set(title=f"memory S: {name}", xlabel=f"largest entry {abs(S).max():.1f}", xticks=[], yticks=[])

print(f"after {STEPS} tokens           " + "".join(f"{n:>18}" for n in NAMES))
print("recall error               " + "".join(f"{e:>18.0%}" for e in errors[-1]))
print("size of the memory |S|     " + "".join(f"{np.linalg.norm(S):>18.1f}" for S in memories))
print("median of 20 more streams  " + "".join(f"{e:>18.0%}" for e in np.median(repeats, axis=0)))
print(f"keys vs key dimension d    {KEYS} vs {D}")
plt.show()
