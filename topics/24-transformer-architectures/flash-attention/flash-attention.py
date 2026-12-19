"""FlashAttention: exact attention without ever storing the N x N matrix.

Streams keys and values block by block through a running softmax, checks the
result against ordinary attention, and counts the traffic to main memory.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
N = 32             # sequence length
BLOCK = 8          # rows of Q, K and V that fit into the fast on-chip memory together
QUERY_BLOCK = 1    # query block whose running statistics are drawn
SEED = 0
D = 8              # head dimension

rng = np.random.default_rng(SEED)
blocks = int(np.ceil(N / BLOCK))
QUERY_BLOCK = min(QUERY_BLOCK, blocks - 1)


def standard_attention(Q, K, V):
    """Builds all N x N scores S, then the softmax P, then the weighted sum of the values."""
    S = Q @ K.T / np.sqrt(D)
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    return P @ V, S


def flash_block(Q_block, K, V):
    """Output for one block of queries. Only one small tile of scores exists at any time."""
    m = np.full(len(Q_block), -np.inf)              # running maximum of the scores
    ell = np.zeros(len(Q_block))                    # running sum of exp(score - m)
    o = np.zeros((len(Q_block), V.shape[1]))        # running weighted sum of the values
    log = []
    for start in range(0, len(K), BLOCK):
        tile = Q_block @ K[start:start + BLOCK].T / np.sqrt(D)
        m_new = np.maximum(m, tile.max(axis=1))
        rescale = np.exp(m - m_new)                 # the old sums were relative to the old maximum
        e = np.exp(tile - m_new[:, None])
        ell = rescale * ell + e.sum(axis=1)
        o = rescale[:, None] * o + e @ V[start:start + BLOCK]
        m = m_new
        log.append([m[0], np.log(ell[0]), rescale[0]])    # statistics of the block's first query
    return o / ell[:, None], np.array(log)


def traffic(n, block, d, bytes_per_number=2):
    """Bytes moved between the large main memory (HBM) and the chip: (standard, flash)."""
    standard = 4 * n * d + 4 * n**2                       # Q, K, V, output; write S, read S, write P, read P
    flash = 2 * n * d + np.ceil(n / block) * 2 * n * d    # Q, output; K and V again for every query block
    return standard * bytes_per_number, flash * bytes_per_number


# --- compute ------------------------------------------------------------
Q, K, V = rng.normal(size=(3, N, D))
exact, S = standard_attention(Q, K, V)
results = [flash_block(Q[i:i + BLOCK], K, V) for i in range(0, N, BLOCK)]
flash = np.concatenate([output for output, _ in results])
log = results[QUERY_BLOCK][1]
standard_bytes, flash_bytes = traffic(N, BLOCK, D)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tiles", "running"], ["tiles", "rescale"], ["traffic", "traffic"]],
                             figsize=(9.5, 8), width_ratios=[1.25, 1], height_ratios=[1.3, 0.8, 1.5],
                             layout="constrained")
ax["tiles"].imshow(abs(S), vmin=0, extent=(0, N, N, 0))
for b in range(1, blocks):
    ax["tiles"].axhline(b * BLOCK, color="0.6", lw=0.8)
    ax["tiles"].axvline(b * BLOCK, color="0.6", lw=0.8)
top = QUERY_BLOCK * BLOCK
ax["tiles"].add_patch(Rectangle((0.1, top), N - 0.2, min(BLOCK, N - top), fill=False, ec="C1", lw=3))
ax["tiles"].set(title=f"|scores|, computed in {BLOCK} × {BLOCK} tiles",
                xlabel="keys (streamed left to right)", ylabel="queries (orange: the block on the right)")
ax["tiles"].grid(False)

steps = np.arange(1, blocks + 1)
ax["running"].plot(steps, log[:, 0], "o-", color="C3", label="running maximum m")
ax["running"].plot(steps, log[:, 1], "o-", color="C2", label="log of the running sum ℓ")
ax["running"].set(title=f"softmax statistics of query {top + 1}",
                  ylim=(min(0, log[:, 0].min()), log[:, :2].max() * 1.45))
ax["running"].legend(loc="upper left")
ax["rescale"].bar(steps, log[:, 2], 0.5, color="C0")
ax["rescale"].set(title="factor applied to the old sums", xlabel="key blocks processed", ylim=(0, 1.05))
for key in ("running", "rescale"):
    ax[key].set(xlim=(0.5, blocks + 0.5), xticks=steps)

lengths = np.arange(16, 129, 16)
ax["traffic"].plot(lengths, traffic(lengths, BLOCK, D)[0] / 1000, "o-", color="C7", label="standard")
for block, style in [(4, ":"), (8, "-"), (16, "--")]:
    ax["traffic"].plot(lengths, traffic(lengths, block, D)[1] / 1000, "C0", ls=style, lw=2,
                       label=f"flash, block size {block}")
ax["traffic"].set(title=f"traffic to main memory (d = {D})", xlabel="sequence length N", ylabel="kilobytes",
                  ylim=(0, None))
ax["traffic"].legend()

print(f"tiles                        {blocks} x {blocks} of size {BLOCK} x {BLOCK}")
print(f"largest |flash - exact|      {abs(flash - exact).max():.0e}")
print(f"scores held at one time      {BLOCK * BLOCK} instead of {N * N}")
print(f"main-memory traffic          standard {standard_bytes:,.0f} bytes, flash {flash_bytes:,.0f} bytes")
real = traffic(8192, 256, 64)
print(f"  real size (N=8192, d=64, block 256)   {real[0] / real[1]:.1f}x less traffic with flash")
print(f"score matrix at N = 128k     {131072**2 * 4 / 1e9:.0f} GB in fp32, never stored by flash")
plt.show()
