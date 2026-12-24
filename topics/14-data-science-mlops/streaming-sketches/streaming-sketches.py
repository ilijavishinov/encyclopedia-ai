"""Streaming sketches: Bloom filter, count-min, HyperLogLog and a reservoir on one Zipf stream.

Every sketch gets the same memory budget in bytes and sees each arrival once; each panel compares
its answer with the exact one and with the theory.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MEMORY = 16384     # bytes per sketch (page: 256 ... 65536)
HASHES = 4         # Bloom k, count-min rows d (1 ... 12)
SKEW = 1.0         # Zipf exponent s of the stream (0 = uniform ... 1.5)
SEED = 11

U, N, NEG, CHUNK = 100_000, 50_000, 2000, 1000
M32 = np.uint64(0xFFFFFFFF)


def hash32(x, seed):
    """The page's 32-bit integer mixer (murmur3-style finaliser); each seed is another hash function."""
    h = (np.asarray(x, np.uint64) ^ np.uint64(((seed + 1) * 0x9E3779B1) & 0xFFFFFFFF)) & M32
    for shift, mult in [(16, 0x85EBCA6B), (13, 0xC2B2AE35)]:
        h = ((h ^ (h >> np.uint64(shift))) * np.uint64(mult)) & M32
    h ^= h >> np.uint64(16)
    h = ((h ^ (h >> np.uint64(15))) * np.uint64(0x2C1B3C6D)) & M32
    return h ^ (h >> np.uint64(12))


rng = np.random.default_rng(SEED)
p = 1 / np.arange(1, U + 1) ** SKEW
stream = rng.choice(U, N, p=p / p.sum())
negatives = np.arange(U, U + NEG)                    # ids that never occur

# --- Bloom filter: m bits, k hash functions ---
m, k = 8 * MEMORY, HASHES
bits = np.zeros(m, bool)
seen, curve = np.zeros(U, bool), []
for start in range(0, N, CHUNK):
    chunk = stream[start:start + CHUNK]
    for i in range(k):
        bits[hash32(chunk, i) % np.uint64(m)] = True
    seen[chunk] = True
    hit = np.all([bits[hash32(negatives, i) % np.uint64(m)] for i in range(k)], axis=0)
    curve.append((seen.sum(), hit.mean()))
curve = np.array(curve)
n_distinct = int(seen.sum())

# --- count-min: d rows of w counters ---
d = HASHES
w = max(1, MEMORY // (4 * d))
C = np.zeros((d, w), np.int64)
cols = [(hash32(stream, 100 + r) % np.uint64(w)).astype(np.int64) for r in range(d)]
for r in range(d):
    np.add.at(C[r], cols[r], 1)
ids = np.flatnonzero(seen)
true_count = np.bincount(stream, minlength=U)[ids]
estimate = np.min([C[r][(hash32(ids, 100 + r) % np.uint64(w)).astype(np.int64)] for r in range(d)], axis=0)
bound = np.e / w * N

# --- HyperLogLog: 2^b registers of 6 bits ---
b = max(4, int(np.floor(np.log2(8 * MEMORY / 6))))
mreg = 2**b
alpha = 0.7213 / (1 + 1.079 / mreg) if mreg >= 128 else {16: 0.673, 32: 0.697, 64: 0.709}[mreg]
h = hash32(stream, 999)
reg_index = (h >> np.uint64(32 - b)).astype(np.int64)
rest = (h << np.uint64(b)) & M32                    # the remaining 32 - b bits, left-aligned
lead0 = np.where(rest > 0, 31 - np.floor(np.log2(np.maximum(rest, 1).astype(np.float64))), 32)
rho = np.minimum(32 - b + 1, lead0 + 1).astype(np.int64)
M = np.zeros(mreg, np.int64)
hll = []
for start in range(0, N, CHUNK):
    sl = slice(start, start + CHUNK)
    np.maximum.at(M, reg_index[sl], rho[sl])
    raw = alpha * mreg**2 / np.sum(2.0 ** -M)
    zeros = np.sum(M == 0)
    est = mreg * np.log(mreg / zeros) if raw <= 2.5 * mreg and zeros > 0 else raw
    hll.append((start + CHUNK, est, len(np.unique(stream[:start + CHUNK]))))
hll = np.array(hll)

# --- reservoir (algorithm R): k slots of 4-byte ids ---
kres = max(1, MEMORY // 4)
slot_item, slot_time = stream[:kres].copy(), np.arange(kres)
for i in range(kres, N):
    j = rng.integers(i + 1)
    if j < kres:
        slot_item[j], slot_time[j] = stream[i], i

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
nn = np.linspace(0, n_distinct, 200)
ax[0, 0].plot(nn, (1 - np.exp(-k * nn / m)) ** k, "C0", label="theory (1 - e^(-kn/m))^k")
ax[0, 0].plot(curve[:, 0], curve[:, 1], "o", color="C1", ms=3, label=f"measured ({NEG} unseen ids)")
ax[0, 0].set(xlabel="distinct items inserted n", ylabel="false-positive rate", title=f"Bloom filter: {m} bits, k = {k}")
ax[0, 0].legend(fontsize=8)
ax[0, 1].semilogx(true_count, estimate - true_count, ".", color="C0", alpha=0.3, ms=3)
ax[0, 1].axhline(bound, color="C3", ls="--", label=f"bound eN = {bound:.0f}")
ax[0, 1].set(xlabel="true count", ylabel="overestimate", title=f"count-min: {d} x {w} counters")
ax[0, 1].legend(fontsize=8)
se = np.where(hll[:, 1] <= 2.5 * mreg, np.sqrt(mreg * (np.exp(hll[:, 2] / mreg) - hll[:, 2] / mreg - 1)) / hll[:, 2],
              1.04 / np.sqrt(mreg))
ax[1, 0].fill_between(hll[:, 0], -2 * se, 2 * se, color="C0", alpha=0.2, label="± 2 standard errors")
ax[1, 0].plot(hll[:, 0], hll[:, 1] / hll[:, 2] - 1, "C1", label="estimate / true - 1")
ax[1, 0].axhline(0, color="0.6", lw=1)
ax[1, 0].set(xlabel="arrivals processed", ylabel="relative error", title=f"HyperLogLog: {mreg} registers")
ax[1, 0].legend(fontsize=8)
counts, edges = np.histogram(slot_time, bins=20, range=(0, N))
ax[1, 1].bar(edges[:-1], counts, width=N / 20 * 0.85, align="edge", color="C1")
ax[1, 1].axhline(kres / 20, color="C0", lw=2, label="uniform: k/20")
ax[1, 1].set(xlabel="arrival number of the kept items", ylabel="kept items per bin", title=f"reservoir: {kres} slots")
ax[1, 1].legend(fontsize=8)

top = np.argmax(true_count)
print(f"stream: {N} arrivals, {n_distinct} distinct ids (skew {SKEW})")
print(f"Bloom: {m / n_distinct:.1f} bits per item, false positives {curve[-1, 1]:.2%}"
      f" (theory {(1 - np.exp(-k * n_distinct / m)) ** k:.2%}), best k = {m / n_distinct * np.log(2):.1f}")
print(f"count-min: {np.mean(estimate - true_count <= bound):.1%} within the bound; top item {true_count[top]}"
      f" -> {estimate[top]}; items seen once estimated {estimate[true_count == 1].mean():.1f} on average")
print(f"HyperLogLog: {hll[-1, 1]:.0f} for {n_distinct} ({hll[-1, 1] / n_distinct - 1:+.2%}, theory ±{se[-1]:.2%})")
share_stream = np.mean(stream == ids[top])
print(f"reservoir: P(kept) = {kres / N:.2%}; top item {share_stream:.1%} of the stream, "
      f"{np.mean(slot_item == ids[top]):.1%} of the sample")
plt.show()
