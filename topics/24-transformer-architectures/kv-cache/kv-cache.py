"""KV cache, MQA and GQA: memory for speed.

Computes how large the key/value cache of a language model gets, and decodes with a
tiny grouped-query attention layer to show that the cache changes the work, not the result.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PRESET = "Llama-3-70B-like"  # any key of PRESETS
KV_HEADS = None              # None = the preset's value; = query heads gives MHA, 1 gives MQA
LOG2_CONTEXT = 17            # context length = 2**17 = 131072 tokens
BATCH = 1                    # concurrent sequences
BYTES = 2                    # per value: 2 (FP16), 1 (FP8), 0.5 (INT4)
PROMPT, TOKENS = 4, 24       # decoding demo: prompt length and final length
SEED = 0

PRESETS = {                  # layers, query heads, K/V heads, head dimension, billion parameters
    "Llama-3-70B-like": (80, 64, 8, 128, 70),
    "Llama-3-8B-like": (32, 32, 8, 128, 8),
    "Llama-2-7B-like (MHA)": (32, 32, 32, 128, 7),
    "Gemma-2-27B-like": (46, 32, 16, 128, 27),
}
layers, heads, preset_kv, head_dim, billions = PRESETS[PRESET]
kv_heads = min(KV_HEADS or preset_kv, heads)


def cache_bytes(kv, context):
    """2 tensors (K and V) x layers x K/V heads x head dimension x tokens x sequences x bytes."""
    return 2 * layers * kv * head_dim * context * BATCH * BYTES


# --- a tiny attention layer with the same sharing of K/V heads ----------
rng = np.random.default_rng(SEED)
q_heads, dim = 16, 4
groups = max(1, round(q_heads * kv_heads / heads))       # K/V heads of the toy layer
x = rng.normal(size=(TOKENS, q_heads * dim))             # one input vector per token
Wq = rng.normal(size=(q_heads * dim, q_heads * dim)) / np.sqrt(q_heads * dim)
Wk, Wv = rng.normal(size=(2, q_heads * dim, groups * dim)) / np.sqrt(q_heads * dim)


def split(a, n_heads):
    """(tokens, n_heads * dim) -> (n_heads, tokens, dim)"""
    return a.reshape(len(a), n_heads, dim).swapaxes(0, 1)


def attend(q, K, V):
    """Every query head reads the K/V head of its group. Queries are the last tokens of the sequence."""
    share = np.arange(q_heads) * groups // q_heads       # which K/V head belongs to query head i
    scores = q @ K[share].swapaxes(1, 2) / np.sqrt(dim)
    n_new, n_all = scores.shape[1:]
    scores[:, np.triu(np.ones((n_new, n_all), bool), n_all - n_new + 1)] = -np.inf   # no looking ahead
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    return (weights @ V[share]).swapaxes(0, 1).reshape(n_new, -1)


def decode(use_cache):
    """Returns the output of the last token after every step, the work done and the final cache."""
    K = V = np.zeros((groups, 0, dim))
    outputs, processed = [], [0]
    for n in range(PROMPT, TOKENS + 1):
        if not use_cache:
            K = V = np.zeros((groups, 0, dim))           # forget everything, start again
        new = x[K.shape[1]:n]                            # tokens whose K and V are not stored yet
        K = np.concatenate([K, split(new @ Wk, groups)], axis=1)
        V = np.concatenate([V, split(new @ Wv, groups)], axis=1)
        outputs.append(attend(split(new @ Wq, q_heads), K, V)[-1])
        processed.append(processed[-1] + len(new))
    return np.array(outputs), processed[1:], K, V


out_cached, work_cached, K, V = decode(use_cache=True)
out_full, work_full, *_ = decode(use_cache=False)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["memory", "memory"], ["work", "cache"]], figsize=(9, 7.5),
                             height_ratios=[1.3, 1], layout="constrained")
context = 2.0 ** np.arange(10, 21)
for kv, color, name in [(heads, "C3", "MHA"), (max(1, round(heads / 8)), "C1", "GQA (h/8)"),
                        (1, "C2", "MQA")]:
    ax["memory"].loglog(context, cache_bytes(kv, context) / 1e9, "--", color=color, lw=1.6, label=name)
ax["memory"].loglog(context, cache_bytes(kv_heads, context) / 1e9, "C0", lw=3, zorder=1.5,
                    label=f"this model ({kv_heads} K/V heads)")
for gb in (24, 80):
    ax["memory"].axhline(gb, color="0.6", ls=":")
    ax["memory"].text(1100, gb * 1.1, f"{gb} GB GPU", color="0.4", fontsize=8.5)
ax["memory"].axvline(2.0**LOG2_CONTEXT, color="k", lw=1)
ax["memory"].plot(2.0**LOG2_CONTEXT, cache_bytes(kv_heads, 2.0**LOG2_CONTEXT) / 1e9, "C0o", ms=8)
ax["memory"].set(title=f"{PRESET}: cache size", xlabel="context length (tokens)", ylabel="KV cache (GB)",
                 xlim=(1024, 2**20))
ax["memory"].set_xticks(2.0 ** np.arange(10, 21, 2), ["1k", "4k", "16k", "64k", "256k", "1M"])
ax["memory"].minorticks_off()
ax["memory"].legend(loc="upper left", ncols=2)

length = range(PROMPT, TOKENS + 1)
ax["work"].plot(length, work_full, "C1", label="recompute everything")
ax["work"].plot(length, work_cached, "C0", label="with KV cache")
ax["work"].set(title="tokens sent through the layer so far", xlabel="length of the text",
               ylabel="token passes",
               xticks=range(PROMPT, TOKENS + 1, 4))
ax["work"].legend()

image = np.r_[K.swapaxes(1, 2).reshape(-1, TOKENS), V.swapaxes(1, 2).reshape(-1, TOKENS)]
ax["cache"].imshow(image, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto", interpolation="none")
ax["cache"].axhline(groups * dim - 0.5, color="k", lw=2)
ax["cache"].axvline(PROMPT - 0.5, color="k", lw=1, ls="--")
ax["cache"].set(title=f"the toy cache: {groups} K/V heads for {q_heads} query heads",
                xlabel="token (dashed: end of prompt)")
ax["cache"].set_yticks([groups * dim / 2 - 0.5, groups * dim * 1.5 - 0.5], ["K", "V"])
ax["cache"].grid(False)

print(f"KV cache at {2**LOG2_CONTEXT} tokens    {cache_bytes(kv_heads, 2**LOG2_CONTEXT) / 1e9:.2f} GB")
print(f"per token and sequence       {cache_bytes(kv_heads, 1) / BATCH / 1024:.1f} KB")
print(f"compared with MHA            {heads / kv_heads:.1f}x smaller")
print(f"query heads per K/V head     {heads / kv_heads:.2f}")
print(f"model weights (FP16)         {2 * billions} GB")
print(f"token passes for {TOKENS} tokens   {work_full[-1]} recomputing vs {work_cached[-1]} cached")
print(f"largest output difference    {abs(out_full - out_cached).max():.0e} (the cache changes nothing)")
plt.show()
