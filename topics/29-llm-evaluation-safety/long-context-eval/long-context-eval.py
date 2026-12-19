"""Long-context evaluation: needles, RULER and effective context.

A toy model of retrieval as signal detection: the needle is found if it matches the
question better than every irrelevant chunk. Computes exact length x depth heatmaps.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
TASK = "niah"        # niah, multi-key, multi-value, variable tracking
TRAINED_LENGTH = 17  # context length used in training, log2 of tokens: 13 = 8k, 15 = 32k, 17 = 128k
WORD_OVERLAP = 1.0   # 1 = the question repeats the needle's words, 0 = pure paraphrase
LOST_IN_MIDDLE = 0.8  # strength of the position penalty

TASKS = {            # name: (line colour, description)
    "niah": ("C0", "single needle"),
    "multi-key": ("C1", "3 look-alike distractors"),
    "multi-value": ("C2", "retrieve all 4 values"),
    "variable tracking": ("C6", "4-hop chain"),
}
LENGTHS = np.linspace(10, 17, 15)   # log2 of tokens: 1k ... 128k
DEPTHS = np.linspace(0, 1, 11)      # 0 = start of the context, 1 = end
CHUNK = 64                          # tokens per haystack chunk
NEEDLE_SD = 0.5                     # noise of the needle's match score
THRESHOLD = 0.856                   # RULER's bar: the score of Llama-2-7B at 4k tokens


def position_penalty(depth, length):
    """Worst in the middle, growing with length, plus a steep penalty beyond the trained length."""
    middle = LOST_IN_MIDDLE * np.sin(np.pi * depth) * (length - 10) / 7
    return -middle - 1.5 * np.maximum(0, length - TRAINED_LENGTH)


def p_retrieve(strength, length, lookalikes=0, lookalike_strength=0.0):
    """Chance that needle score ~ N(strength, NEEDLE_SD^2) beats M chunks with scores ~ N(0, 1).

    For a fixed needle score x, all M chunks are below it with probability Phi(x)^M;
    then average over x (a sum over a grid of the noise eps).
    """
    eps = np.linspace(-5, 5, 41)
    weight = norm.pdf(eps) * (eps[1] - eps[0])
    x = strength[..., None] + NEEDLE_SD * eps
    log_win = 2 ** length / CHUNK * norm.logcdf(x)
    if lookalikes:
        log_win = log_win + lookalikes * norm.logcdf((x - lookalike_strength) / NEEDLE_SD)
    return np.minimum(1, (weight * np.exp(log_win)).sum(axis=-1))


def accuracy(task, length):
    """Accuracy at every depth for one context length."""
    mu = 2.8 + 2.7 * WORD_OVERLAP           # how strongly the question matches the needle
    strength = mu + position_penalty(DEPTHS, length)
    if task == "niah":
        return p_retrieve(strength, length)
    if task == "multi-key":                 # look-alikes match almost as well, at random positions
        return p_retrieve(strength, length, 3, mu - 1.5 + position_penalty(DEPTHS, length).mean())
    # four needles spread over the context: all of them must be found
    weaker = 0.8 if task == "variable tracking" else 0.0   # a hop matches the question less directly
    result = np.ones(len(DEPTHS))
    for j in range(4):
        depth = (DEPTHS + j / 4) % 1 if j else DEPTHS
        result *= p_retrieve(mu - weaker + position_penalty(depth, length), length)
    return result


def effective_length(curve):
    """Index of the longest length up to which the curve never falls below the threshold (-1: none)."""
    return int(np.append(curve < THRESHOLD, True).argmax()) - 1


def tokens(length):
    return f"{2 ** length / 1024:.0f}k"


# --- compute ------------------------------------------------------------
# one depth x length table per task
grids = {task: np.array([accuracy(task, length) for length in LENGTHS]).T for task in TASKS}
curves = {task: grid.mean(axis=0) for task, grid in grids.items()}
grid, curve = grids[TASK], curves[TASK]
eff = effective_length(curve)

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.2, 1], sharex=True,
                              layout="constrained")
image = top.imshow(grid, aspect="auto", cmap="RdBu", vmin=0, vmax=1, extent=(9.75, 17.25, 1.05, -0.05))
for j, depth in enumerate(DEPTHS):
    for i, length in enumerate(LENGTHS):
        value = grid[j, i]
        top.text(length, depth, f"{100 * value:.0f}", ha="center", va="center", fontsize=8,
                 color="k" if 0.2 < value < 0.8 else "white")
top.grid(False)
top.set(title=f"accuracy (%) by needle position: {TASK} ({TASKS[TASK][1]})", ylabel="needle depth")
top.set_yticks([0, 0.5, 1], ["start", "middle", "end"])
for name, values in curves.items():
    ax.plot(LENGTHS, values, color=TASKS[name][0], lw=3 if name == TASK else 1.4, label=name)
ax.axhline(THRESHOLD, color="0.5", ls="--", lw=1.2, label=f"RULER threshold {THRESHOLD:.1%}")
if eff >= 0:
    ax.plot(LENGTHS[eff], curve[eff], "o", color="k", ms=8, label="effective length")
if TRAINED_LENGTH < 17:
    for a in (top, ax):
        a.axvline(TRAINED_LENGTH + 0.25, color="k", ls=":", lw=1.5)
ax.set_xticks(range(10, 18), [tokens(length) for length in range(10, 18)])
ax.set(title="averaged over depth", xlabel="context length (tokens)", ylabel="accuracy", ylim=(0, 1.04))
ax.legend(loc="lower left")

print(f"task               {TASK} ({TASKS[TASK][1]})")
print(f"claimed context    {tokens(TRAINED_LENGTH)}")
print(f"effective length   {tokens(LENGTHS[eff]) if eff >= 0 else '< 1k'}")
print(f"{'accuracy at':<19}" + "".join(f"{tokens(length):>7}" for length in LENGTHS[::2]))
for name, values in curves.items():
    print(f"  {name:<17}" + "".join(f"{v:7.1%}" for v in values[::2]))
plt.show()
