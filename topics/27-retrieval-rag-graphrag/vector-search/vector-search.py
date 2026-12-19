"""Embeddings & vector search: recall against work with random-hyperplane hashing.

Hashes 4000 vectors with random planes and compares the query only with the
vectors that share a bucket. Shows how many true neighbours that shortcut keeps.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "clustered"    # clustered (like embeddings), noise (no structure)
BITS = 6              # hash bits per table, 2 to 12
TABLES = 4            # number of hash tables, 1 to 24
K = 10                # neighbours wanted
SEED = 21
N, DIM, QUERIES, MAX_BITS, MAX_TABLES = 4000, 32, 40, 12, 24

rng = np.random.default_rng(SEED)
centres = rng.normal(size=(60, DIM))


def sample(n):
    """Unit vectors: topic groups around 60 centres, or plain Gaussian directions."""
    X = rng.normal(size=(n, DIM))
    if DATA == "clustered":
        X = centres[rng.integers(0, 60, n)] + 0.5 * X
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def hash_codes(X, planes):
    """One bit per plane: on which side does the vector fall? Shape (vectors, tables, bits)."""
    return np.einsum("nd,tbd->ntb", X, planes) > 0


def recall_and_work(bits):
    """Average recall@k and share of the collection compared, after 1, 2, ... tables."""
    recall, work = np.zeros(MAX_TABLES), np.zeros(MAX_TABLES)
    for q in range(QUERIES):
        same_bucket = (codes[:, :, :bits] == query_codes[q, :, :bits]).all(axis=2)
        compared = np.logical_or.accumulate(same_bucket, axis=1)   # found by any table so far
        recall += compared[true_top[q]].mean(axis=0) / QUERIES
        work += compared.mean(axis=0) / QUERIES
    return recall, work


def chance_compared(cosine, bits, tables):
    same_bit = 1 - np.arccos(np.clip(cosine, -1, 1)) / np.pi
    return 1 - (1 - same_bit**bits) ** tables


# --- compute ------------------------------------------------------------
docs, queries = sample(N), sample(QUERIES)
cosine = queries @ docs.T                              # exact search: every pair
true_top = np.argsort(-cosine, axis=1)[:, :K]
planes = rng.normal(size=(MAX_TABLES, MAX_BITS, DIM))
codes, query_codes = hash_codes(docs, planes), hash_codes(queries, planes)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1, 1.3], layout="constrained")
near = np.take_along_axis(cosine, true_top, axis=1).ravel()
for values, color, name in [(cosine.ravel(), "C0", "all vectors"), (near, "C1", f"true {K} nearest")]:
    height, edges = np.histogram(values, bins=48, range=(-0.6, 1))
    top.bar(edges[:-1], 0.62 * height / height.max(), np.diff(edges) * 0.9, align="edge",
            color=color, alpha=0.5, label=name)
c = np.linspace(-0.6, 1, 300)
top.plot(c, chance_compared(c, BITS, TABLES), "k", lw=2, label="chance to be compared (theory)")
top.set(xlabel="cosine similarity to the query", ylabel="P(compared)", ylim=(0, 1.04),
        title=f"{BITS} bits per table, {TABLES} tables, {DATA} data")
top.legend(loc="upper left")

for bits in sorted({3, 6, 9, 12, BITS}):
    r, w = recall_and_work(bits)
    mine = bits == BITS
    bottom.plot(np.r_[0, 100 * w], np.r_[0, r], ".-" if mine else "-", color="C0" if mine else "C2",
                lw=2.5 if mine else 1.2, label=f"{bits} bits, 1 to {MAX_TABLES} tables" if mine else None)
    if mine:
        recall, work = r[TABLES - 1], w[TABLES - 1]
        bottom.set_xlim(0, min(100, 105 * max(w[-1], 0.3)))
    else:
        i = {3: 0, 6: 3}.get(bits, -1)
        shift = (-12, 6) if bits == 12 else (5, -10)
        bottom.annotate(f"{bits} bits", (100 * w[i], r[i]), xytext=shift, textcoords="offset points", color="C2")
bottom.plot([0, 100], [0, 1], "--", color="0.5", label="comparing a random subset")
bottom.plot(100 * work, recall, "o", color="C1", ms=9, label="your setting")
bottom.set(xlabel="share of the collection compared (%)", ylabel=f"recall@{K}", ylim=(0, 1.04))
bottom.legend(loc="lower right")

print(f"data                  {DATA}, {N} vectors in {DIM} dimensions")
print(f"recall@{K:<15}{recall:.1%}")
print(f"vectors compared      {work:.1%} of the collection")
print(f"P(compared)           {chance_compared(0.8, BITS, TABLES):.0%} at cosine 0.8, "
      f"{chance_compared(0.2, BITS, TABLES):.0%} at cosine 0.2")
plt.show()
