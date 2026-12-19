"""Multi-head latent attention (MLA): cache a small latent instead of keys and values.

Compresses the key/value matrices of a toy layer into one latent vector per
token and measures how much the attention output changes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LATENT = 16            # latent width d_c, 1 to 64
INDEPENDENCE = 0.15    # 0 = all heads share one low-rank structure, 1 = unrelated heads
SEED = 1
HIDDEN, HEADS, HEAD_DIM, TOKENS = 64, 8, 16, 40
SHARED_RANK = 12       # rank of the structure that the heads share

rng = np.random.default_rng(SEED)


def make_projection(basis):
    """Key or value matrix of all heads stacked: shared low-rank part + independent noise."""
    mix = rng.normal(0, 1 / np.sqrt(SHARED_RANK), (HEADS * HEAD_DIM, SHARED_RANK))
    noise = rng.normal(0, 0.9, (HEADS * HEAD_DIM, HIDDEN))
    return (1 - INDEPENDENCE) * mix @ basis + INDEPENDENCE * noise


def softmax(scores):
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def full_attention(H):
    """Ordinary multi-head attention. The cache holds K and V of every head."""
    K = (H @ W_k.T).reshape(TOKENS, HEADS, HEAD_DIM)
    V = (H @ W_v.T).reshape(TOKENS, HEADS, HEAD_DIM)
    weights = softmax(np.einsum("hd,thd->ht", queries, K) / np.sqrt(HEAD_DIM))
    return np.einsum("ht,thd->hd", weights, V)


def latent_attention(H, width):
    """MLA. The cache holds only C. Keys are never rebuilt: the up-projection is absorbed by the query."""
    down = directions[:width]                         # W_DKV: hidden state -> latent
    up_k = (W_k @ down.T).reshape(HEADS, HEAD_DIM, width)       # W_UK and W_UV: latent -> every head
    up_v = (W_v @ down.T).reshape(HEADS, HEAD_DIM, width)
    C = H @ down.T                                    # the cache: TOKENS x width
    latent_queries = np.einsum("hd,hdc->hc", queries, up_k)     # q' (W_UK c) = (W_UK' q)' c
    weights = softmax(latent_queries @ C.T / np.sqrt(HEAD_DIM))
    return np.einsum("hdc,hc->hd", up_v, weights @ C)           # average the latents, expand once


# --- compute ------------------------------------------------------------
basis = rng.normal(size=(SHARED_RANK, HIDDEN))
W_k, W_v = make_projection(basis), make_projection(basis)
H = rng.normal(0, 2 / np.sqrt(HIDDEN), (TOKENS, HIDDEN))        # hidden states of the past tokens
queries = rng.normal(size=(HEADS, HEAD_DIM))                    # the current token's query per head

# A trained model learns its down-projection. Here the best one for a fixed layer is computed: by the
# Eckart-Young theorem it consists of the top right-singular vectors of the stacked matrices.
_, singular, directions = np.linalg.svd(np.r_[W_k, W_v], full_matrices=False)

exact = full_attention(H)
widths = np.arange(1, HIDDEN + 1)
error = np.array([np.linalg.norm(latent_attention(H, w) - exact) for w in widths]) / np.linalg.norm(exact)
energy = np.cumsum(singular**2) / np.sum(singular**2)
unexplained = np.sqrt(np.clip(1 - energy, 0, None))

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 8.5), height_ratios=[1, 1.2, 1],
                                          layout="constrained")
top.bar(widths, singular, color=["C0" if w <= LATENT else "0.82" for w in widths])
top.set(title=f"singular values of the stacked K/V matrices (blue: kept with d_c = {LATENT})",
        xlabel="latent direction", xlim=(0, HIDDEN + 1))
middle.plot(widths, error, "C0", lw=2.4, label="error of the attention output")
middle.plot(widths, unexplained, "C2--", label="share of K/V not captured (square root of the energy)")
middle.axvline(LATENT, color="k", lw=1)
middle.plot(LATENT, error[LATENT - 1], "o", color="C0", ms=8)
middle.set(title=f"relative error with d_c = {LATENT}: {error[LATENT - 1]:.1%}", xlabel="latent width d_c",
           xlim=(0, HIDDEN + 1), ylim=(0, None))
middle.yaxis.set_major_formatter("{x:.0%}")
middle.legend()

heads, dim, latent, rope_key = 128, 128, 512, 64      # DeepSeek-V3
cache = {"MHA": 2 * heads * dim, "GQA, 8 groups": 2 * 8 * dim, "MQA": 2 * dim,
         "MLA (512 + 64)": latent + rope_key}
bars = bottom.barh(list(cache), list(cache.values()), color=["C3", "C1", "C2", "C0"])
bottom.bar_label(bars, [f"{v:,}" for v in cache.values()], padding=4)
bottom.invert_yaxis()
bottom.set(title="numbers cached per token and layer, DeepSeek-V3 sizes", xscale="log", xlim=(100, 90_000))
bottom.grid(axis="y", visible=False)

full_cache = 2 * HEADS * HEAD_DIM
print(f"toy layer                 {HEADS} heads x {HEAD_DIM} dims, hidden size {HIDDEN}")
print(f"cache per token           {full_cache} numbers (K and V)  ->  {LATENT} (latent)")
print(f"compression               {full_cache / LATENT:.1f}x")
print(f"attention-output error    {error[LATENT - 1]:.1%}")
print(f"energy in {SHARED_RANK} directions   {energy[SHARED_RANK - 1]:.1%}")
mha, mla = 2 * heads * dim, latent + rope_key
print(f"DeepSeek-V3               {mha:,} -> {mla}: {mha / mla:.0f}x smaller")
plt.show()
