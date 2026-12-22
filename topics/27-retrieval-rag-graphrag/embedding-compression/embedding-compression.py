"""Embedding compression: Matryoshka truncation, int8 and binary quantization.

Simulated embeddings are shrunk in two ways, fewer dimensions and fewer bits per dimension, and every
version is scored by how often it still puts the exact float32 nearest neighbour into its top 10.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DIMS = 64               # dimensions kept: 8, 16, 32, 64, 128 or 256
PRECISION = "binary"    # "float32", "int8", "binary" or "binary+rescore"
RESCORE = 4             # binary+rescore: rescore RESCORE x 10 Hamming hits with the float query (1 ... 10)
MATRYOSHKA = True       # True: leading dimensions are the reliable ones (trained with a Matryoshka loss)
SEED = 2

N, Q, D, TOP = 2000, 100, 256, 10
ALL_DIMS = [8, 16, 32, 64, 128, 256]
METHODS = ["float32", "int8", "binary", "binary+rescore"]


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def hadamard_rotation(d, rng):
    """Random signs + Hadamard matrix: an orthogonal map that spreads every input dim over all outputs."""
    H = np.array([[1.0]])
    while len(H) < d:
        H = np.block([[H, H], [H, -H]])
    return (rng.choice([-1.0, 1.0], d)[:, None] * H) / np.sqrt(d)


rng = np.random.default_rng(SEED)
noise = np.sqrt(np.arange(D) + 1.0)
noise *= 2.5 / np.sqrt(np.mean(noise ** 2))           # query noise grows with the dimension index
docs = rng.normal(size=(N, D))
queries = docs[rng.integers(0, N, Q)] + rng.normal(size=(Q, D)) * noise   # a noisy view of one document
if not MATRYOSHKA:                                     # ordinary model: reliable and noisy dims mixed evenly
    rot = hadamard_rotation(D, rng)
    docs, queries = docs @ rot, queries @ rot
docs, queries = unit(docs), unit(queries)
exact_nn = (queries @ docs.T).argmax(1)               # the reference: full float32 search


def top(scores, k):
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]   # ties: lower index first


def search(method, m, rescore=RESCORE):
    d, q = unit(docs[:, :m]), unit(queries[:, :m])    # Matryoshka: cut, then re-normalise
    if method == "float32":
        s = q @ d.T
    elif method == "int8":                             # 256 levels per dim, range calibrated on the corpus
        lo, hi = d.min(0), d.max(0)
        code = np.round((d - lo) / (hi - lo) * 255)
        s = q @ (lo + code / 255 * (hi - lo)).T
    else:
        bd, bq = d > 0, q > 0                          # one bit per dim: the sign
        s = -(bq[:, None, :] != bd[None, :, :]).sum(2).astype(float)   # minus the Hamming distance
        if method == "binary+rescore":                 # float query . (+-1) document, on a short list only
            cand = top(s, TOP * rescore)
            sign = np.where(bd, 1.0, -1.0)
            s = np.full(s.shape, -np.inf)
            for i, c in enumerate(cand):
                s[i, c] = sign[c] @ q[i]
    hit = np.mean([nn in row for nn, row in zip(exact_nn, top(s, TOP))])
    return hit, s


def nbytes(method, m):
    return {"float32": 4 * m, "int8": m}.get(method, m / 8)


# --- compute ------------------------------------------------------------
curves = {meth: [search(meth, m)[0] for m in ALL_DIMS] for meth in METHODS}
recall, scores = search(PRECISION, DIMS)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for i, meth in enumerate(METHODS):
    ax[0].plot([nbytes(meth, m) for m in ALL_DIMS], curves[meth], "o-", color=f"C{i}", label=meth)
ax[0].plot(nbytes(PRECISION, DIMS), recall, "o", ms=14, mfc="none", mec="k", mew=2, label="chosen")
ax[0].set(xscale="log", xlabel="bytes per vector (log scale)", ylabel="exact neighbour in top 10",
          title=f"Matryoshka-trained: {MATRYOSHKA}", ylim=(0, 1.03))
ax[0].legend(loc="lower right")

full, s0 = queries[0] @ docs.T, scores[0]
shown = np.isfinite(s0)
ax[1].scatter(full[shown], s0[shown], s=6, color="0.6", label="documents")
ax[1].scatter(full[exact_nn[0]], s0[exact_nn[0]], s=60, color="C1", label="exact nearest neighbour")
ax[1].set(xlabel="exact cosine (float32, 256 dims)", ylabel=f"{PRECISION} score, {DIMS} dims",
          title="Query 1: exact vs. compressed score")
ax[1].legend(loc="upper left")

print(f"setting            {PRECISION}, {DIMS} dims, Matryoshka={MATRYOSHKA}")
print(f"bytes per vector   {nbytes(PRECISION, DIMS):g} (float32 at 256 dims: 1024)")
print(f"neighbour in top10 {recall:.2f}")
for meth in METHODS:
    print(f"{meth:<18} " + "  ".join(f"{m}:{r:.2f}" for m, r in zip(ALL_DIMS, curves[meth])))
plt.show()
