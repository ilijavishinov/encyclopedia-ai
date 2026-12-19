"""Sparse attention: each token looks at a few positions only.

Builds the common sparse patterns, counts the work they save, and follows how
far information travels when layers are stacked.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
PATTERN = "window"     # any key of PATTERNS
N = 40                 # sequence length
WINDOW = 4             # window size, the token itself included
GLOBAL_TOKENS = 1      # global tokens (bigbird) or attention sinks (sinks)
RANDOM_LINKS = 1       # random keys per query (bigbird)
LAYERS = 4             # layers shown in the receptive-field panel
CAUSAL = True          # False: bidirectional, as in the encoders Longformer and BigBird
SEED = 3

query, key = np.indices((N, N))                # row = query i, column = key j
distance = abs(query - key)
near = distance < WINDOW
PATTERNS = {                                   # True where query i may look at key j
    "full": np.ones((N, N), dtype=bool),
    "window": near,
    "dilated": near | (distance % WINDOW == 0),                        # Sparse Transformer
    "bigbird": near | (key < GLOBAL_TOKENS) | (query < GLOBAL_TOKENS),  # plus random links, see below
    "sinks": near | (key < GLOBAL_TOKENS),                             # StreamingLLM
}
rng = np.random.default_rng(SEED)
for i in range(N):
    PATTERNS["bigbird"][i, rng.integers(0, i + 1 if CAUSAL else N, RANDOM_LINKS)] = True
if CAUSAL:
    PATTERNS = {name: mask & (key <= query) for name, mask in PATTERNS.items()}


def sparse_attention(Q, K, V, mask):
    """Ordinary attention, but query i touches only the keys in its set S(i)."""
    out, work = np.empty_like(V), 0
    for i, q in enumerate(Q):
        S = np.flatnonzero(mask[i])
        scores = K[S] @ q / np.sqrt(K.shape[1])
        weights = np.exp(scores - scores.max())
        out[i] = weights / weights.sum() @ V[S]
        work += len(S)                         # scores computed for this query
    return out, work


def receptive_field(mask, layers):
    """Row l: tokens that can influence the last token after l + 1 layers."""
    reached = np.arange(N) == N - 1
    history = []
    for _ in range(layers):
        reached = reached | mask[reached].any(axis=0)     # add everything the reached tokens look at
        history.append(reached)
    return np.array(history)


def first_layer(condition):
    """1-based index of the first True, or a dash."""
    return condition.argmax() + 1 if condition.any() else "-"


# --- compute ------------------------------------------------------------
mask = PATTERNS[PATTERN]
Q, K, V = rng.normal(size=(3, N, 8))
out, work = sparse_attention(Q, K, V, mask)
full_work = PATTERNS["full"].sum()

scores = np.where(mask, Q @ K.T / np.sqrt(8), -np.inf)    # the same result the expensive way
dense = np.exp(scores - scores.max(axis=1, keepdims=True))
dense = dense / dense.sum(axis=1, keepdims=True) @ V
field = receptive_field(mask, N)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["mask", "field"], ["speed", "speed"]], figsize=(9.5, 8.5),
                             width_ratios=[1.7, 1], height_ratios=[1.9, 1], layout="constrained")
blocked = np.where(key > query, 0, 1) if CAUSAL else np.ones((N, N))
ax["mask"].imshow(np.where(mask, 2, blocked), cmap=ListedColormap(["white", "0.92", "C0"]), vmin=0, vmax=2)
ax["mask"].set(title=f'"{PATTERN}": who looks at whom (blue = allowed)', xlabel="key", ylabel="query")
ax["field"].imshow(field[:LAYERS].T, cmap=ListedColormap(["0.92", "C1"]), vmin=0, vmax=1, aspect="auto",
                   interpolation="nearest")
ax["field"].set_xticks(range(LAYERS), range(1, LAYERS + 1))
ax["field"].set_xticks(np.arange(LAYERS - 1) + 0.5, minor=True)
ax["field"].grid(which="minor", color="white", lw=3)
ax["field"].tick_params(which="minor", length=0)
ax["field"].set(title=f"tokens that reach token {N - 1}", xlabel="layers stacked", ylabel="token")
for key_ in ("mask", "field"):
    ax[key_].grid(False, which="major")

depth = min(N, 16)
for k, (name, pattern) in enumerate(PATTERNS.items()):
    share = np.r_[1 / N, receptive_field(pattern, depth).mean(axis=1)]
    ax["speed"].plot(share, "o-", ms=4, color=f"C{k}", lw=3 if name == PATTERN else 1.5,
                     label=f"{name} ({pattern.sum() / full_work:.0%} of the work)")
ax["speed"].set(title="how much of the sequence the last token can draw on", xlabel="layers stacked",
                ylabel="share of the tokens", ylim=(0, 1.05))
ax["speed"].legend(loc="lower right")

print(f"pattern                       {PATTERN}, window {WINDOW}")
print(f"attended pairs                {work} / {full_work} = {work / full_work:.1%} of full attention")
print(f"most keys for one query       {mask.sum(axis=1).max()}")
print(f"layers until token 0 arrives  {first_layer(field[:, 0])}")
print(f"layers until all tokens do    {first_layer(field.all(axis=1))}")
print(f"window formula L(w-1)+1 >= N  {int(np.ceil((N - 1) / (WINDOW - 1)))} layers")
print(f"same as dense with a mask     largest difference {abs(out - dense).max():.0e}")
plt.show()
