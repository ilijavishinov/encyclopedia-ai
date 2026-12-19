"""Transformer-XL: segment-level memory.

Runs a small random transformer segment by segment with cached hidden states,
and shows which earlier tokens can influence one output token.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
USE_MEMORY = True      # False: vanilla transformer, every segment starts from nothing
SEGMENT = 6            # segment length
MEMORY = 6             # cached positions per layer
LAYERS = 4
SEGMENTS = 4           # number of segments
POSITION = None        # output token to explain, counted from 0; None = the last one
SEED = 0
WIDTH = 16             # size of the hidden states of the toy network

n = SEGMENT * SEGMENTS
memory = MEMORY if USE_MEMORY else 0
POSITION = n - 1 if POSITION is None else POSITION


def visible(i):
    """First and last position that token i can use: its own segment up to itself, plus the memory."""
    start = i // SEGMENT * SEGMENT
    return max(0, start - memory), i


def reach_map():
    """can[l, j]: does state j of layer l influence the chosen output? Walk down from the top layer."""
    can = np.zeros((LAYERS + 1, n), dtype=bool)
    can[LAYERS, POSITION] = True
    for layer in range(LAYERS, 0, -1):
        for i in np.flatnonzero(can[layer]):
            first, last = visible(i)
            can[layer - 1, first:last + 1] = True
    return can


def run(tokens):
    """The network itself. Queries: current segment. Keys and values: cached states + current segment."""
    cache = [np.empty((0, WIDTH))] * LAYERS
    outputs = []
    for segment in np.split(tokens, SEGMENTS):
        h = segment
        for layer, (Wq, Wk, Wv, distance_bias) in enumerate(weights):
            context = np.r_[cache[layer], h]                         # in training: no gradient into the cache
            cache[layer] = context[max(0, len(context) - memory):]   # remember the newest states
            query_at = np.arange(len(h)) + len(context) - len(h)
            distance = query_at[:, None] - np.arange(len(context))
            scores = (h @ Wq) @ (context @ Wk).T / np.sqrt(WIDTH)
            scores += distance_bias[np.maximum(distance, 0)]     # relative positions: only i - j matters
            scores[distance < 0] = -np.inf                       # causal
            a = np.exp(scores - scores.max(axis=1, keepdims=True))
            a /= a.sum(axis=1, keepdims=True)
            h = h + np.tanh(a @ (context @ Wv))                  # residual connection
        outputs.append(h)
    return np.concatenate(outputs)


# --- compute ------------------------------------------------------------
can = reach_map()
first = can[0].argmax()

rng = np.random.default_rng(SEED)
weights = [(*rng.normal(0, 1 / np.sqrt(WIDTH), (3, WIDTH, WIDTH)), rng.normal(0, 0.5, n + memory))
           for _ in range(LAYERS)]             # W_q, W_k, W_v and one score offset per distance
tokens = rng.normal(size=(n, WIDTH))
output = run(tokens)[POSITION]
influence = np.zeros(n)                        # change one input token, measure the change of the output
for j in range(n):
    changed = tokens.copy()
    changed[j] += rng.normal(0, 0.1, WIDTH)
    influence[j] = np.linalg.norm(run(changed)[POSITION] - output)

edge = POSITION // SEGMENT * SEGMENT           # how far it would reach if the text had no beginning
if USE_MEMORY:
    edge -= memory
    for _ in range(LAYERS - 1):
        edge = edge // SEGMENT * SEGMENT - memory

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True, height_ratios=[1.6, 1],
                                  layout="constrained")
for (layer, j), on in np.ndenumerate(can):
    color = f"C{j // SEGMENT}" if on else "0.93"
    top.add_patch(Rectangle((j + 0.08, layer - 0.38), 0.84, 0.76, lw=0, color=color))
top.add_patch(Rectangle((POSITION + 0.04, LAYERS - 0.42), 0.92, 0.84, fill=False, lw=2.5))
top.set_yticks(range(LAYERS + 1), ["input"] + [f"layer {k}" for k in range(1, LAYERS + 1)])
top.set(title="states that can influence the framed output (colour = segment)", xlim=(0, n),
        ylim=(-0.6, LAYERS + 0.6))
top.grid(False)
bottom.bar(np.arange(n) + 0.5, influence, 0.84, color=[f"C{j // SEGMENT}" for j in range(n)])
bottom.set(title="measured: change of the output when one input token changes", xlabel="position",
           yscale="log", ylim=(influence[influence > 0].min() / 3, influence.max() * 2))
for a in (top, bottom):
    for k in range(1, SEGMENTS):
        a.axvline(k * SEGMENT, color="k", ls="--", lw=1.2)

print(f"selected position        {POSITION + 1} of {n}")
print(f"input tokens reachable   {can[0].sum()}")
print(f"  found by changing them {(influence > 0).sum()}")
print(f"segments reached         {POSITION // SEGMENT - first // SEGMENT + 1}")
print(f"reach in a long text     {POSITION - edge + 1}")
print(f"cache per layer          {memory} states")
plt.show()
