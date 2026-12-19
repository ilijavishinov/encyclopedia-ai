"""Transformer families: encoder, decoder, prefix-LM, encoder-decoder.

Runs the same attention layer with the mask of each family, and shows which
positions the family is trained to predict.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "encoder"     # encoder, decoder, prefix, encoder-decoder
PREFIX = 4             # prefix-LM: number of prompt tokens, 1 to 7
MASKING_RATE = 0.25    # share of the tokens hidden in masked-language modelling
SELECTED = 5           # token (row) whose view is highlighted
SEED = 0

SOURCE = "the cat sat on the mat and slept".split()
TARGET = "le chat dormait <eos>".split()
rng = np.random.default_rng(SEED)


def allowed_pairs(family, n, n_out=0):
    """True where the row token (query) may look at the column token (key)."""
    causal = lambda size: np.tril(np.ones((size, size), dtype=bool))
    if family == "encoder":
        return np.ones((n, n), dtype=bool)
    if family == "decoder":
        return causal(n)
    if family == "prefix":
        mask = causal(n)
        mask[:, :PREFIX] = True                # the prompt is visible to everyone, also to itself
        return mask
    # One big mask for the picture; a real model runs these three blocks as separate attention layers.
    mask = np.zeros((n + n_out, n + n_out), dtype=bool)
    mask[:n, :n] = True                        # encoder self-attention: both directions
    mask[n:, :n] = True                        # cross-attention: every output token sees the whole input
    mask[n:, n:] = causal(n_out)               # decoder self-attention: only the past
    return mask


def attention(X, allowed):
    """softmax(Q K' / sqrt(d) + M) V, with M = 0 where allowed and -inf where blocked."""
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    scores = Q @ K.T / np.sqrt(K.shape[1]) + np.where(allowed, 0, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ V, weights


def objective():
    """(input token, target or None) for every position that is fed to the predicting stack."""
    if FAMILY == "encoder":                    # hide some tokens, predict exactly those
        k = max(1, round(MASKING_RATE * len(SOURCE)))
        hidden = rng.permutation(len(SOURCE))[:k]
        return [("[MASK]", w) if i in hidden else (w, None) for i, w in enumerate(SOURCE)]
    if FAMILY == "encoder-decoder":            # the output, shifted right by one
        return list(zip(["<bos>"] + TARGET[:-1], TARGET))
    first = PREFIX - 1 if FAMILY == "prefix" else 0            # no loss inside the prompt
    following = SOURCE[1:] + [None]
    return [(w, following[i] if i >= first else None) for i, w in enumerate(SOURCE)]


# --- compute ------------------------------------------------------------
n, seq2seq = len(SOURCE), FAMILY == "encoder-decoder"
tokens = SOURCE + (TARGET if seq2seq else [])
allowed = allowed_pairs(FAMILY, n, len(TARGET))
W_q, W_k, W_v = rng.normal(0, 1 / np.sqrt(8), (3, 16, 8))          # one random, untrained head
X = rng.normal(size=(len(tokens), 16))
output, weights = attention(X, allowed)

changed = X.copy()
changed[n - 1] += 1                            # edit the last input token: whose output changes?
effect = np.abs(attention(changed, allowed)[0] - output).max(axis=1) > 1e-12
strip = objective()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["mask", "weights"], ["loss", "loss"]], figsize=(9.5, 6.3),
                             height_ratios=[4, 1], layout="constrained")
state = np.where(allowed, 1, 0)
state[SELECTED] *= 2
ax["mask"].imshow(state, cmap=ListedColormap(["0.93", "C0", "C1"]), vmin=0, vmax=2, alpha=0.75)
ax["mask"].set_title(f"mask of the {FAMILY} (orange: what row {SELECTED + 1} sees)")
ax["weights"].imshow(weights, vmin=0, vmax=weights.max())
ax["weights"].set_title("weights of one random head with this mask")
for key in ("mask", "weights"):
    ax[key].set_xticks(range(len(tokens)), tokens, rotation=45)
    ax[key].set_yticks(range(len(tokens)), tokens)
    ax[key].set(xlabel="key (looked at)", ylabel="query (looking)")
    ax[key].grid(False)
    ax[key].set_xticks(np.arange(len(tokens) - 1) + 0.5, minor=True)      # white lines between the cells
    ax[key].set_yticks(np.arange(len(tokens) - 1) + 0.5, minor=True)
    ax[key].grid(which="minor", color="white", lw=2)
    ax[key].tick_params(which="minor", length=0)
    if FAMILY == "prefix":
        ax[key].add_patch(Rectangle((-0.5, -0.5), PREFIX, PREFIX, fill=False, lw=2))
    if seq2seq:
        ax[key].axhline(n - 0.5, color="k", lw=1.5)
        ax[key].axvline(n - 0.5, color="k", lw=1.5)

for i, (word, target) in enumerate(strip):
    color = "0.93" if target is None else "C3" if word == "[MASK]" else "C0"
    alpha = 1 if target is None else 0.5
    ax["loss"].add_patch(Rectangle((i + 0.03, 1), 0.94, 1, color=color, alpha=alpha, lw=0))
    ax["loss"].text(i + 0.5, 1.5, word, ha="center", va="center", fontsize=9)
    if target is not None:
        ax["loss"].text(i + 0.5, 0.5, f"→ {target}", ha="center", va="center", weight="bold", fontsize=9)
ax["loss"].set(xlim=(0, max(len(strip), 8)), ylim=(0, 2.1),
               title="training objective: input token → what it must predict")
ax["loss"].axis("off")

print(f"family                          {FAMILY}")
print(f"allowed pairs, self-attention   {allowed[:n, :n].sum()} / {n * n}")
if seq2seq:
    print(f"  decoder self-attention        {allowed[n:, n:].sum()} / {len(TARGET)**2}")
    print(f"  cross-attention               {allowed[n:, :n].sum()} / {n * len(TARGET)}")
print(f"positions with a loss           {sum(t is not None for _, t in strip)} of {len(strip)}")
print(f"editing input '{SOURCE[-1]}' changes   {effect.sum()} of {len(tokens)} outputs")
how = "not native (fills blanks)" if FAMILY == "encoder" else "left to right"
print(f"generation                      {how}")
plt.show()
