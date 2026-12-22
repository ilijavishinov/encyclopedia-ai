"""Small-to-big retrieval: search with sentences, read windows or parent chunks.

Sentences are random vectors that share a little of their document's topic. A question is a noisy copy of
one sentence and also needs the sentence that names the subject, 0-5 places earlier. Four ways to fill the
language model's budget are compared.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BUDGET = 16        # sentences the language model may read (8 ... 32)
CHUNK = 6          # chunk size C for big chunks and parent chunks (2 ... 12)
WINDOW = 2         # sentence window: +-WINDOW neighbours (0 ... 5)
SEED = 3

DIM, N_DOCS, N_SENT, N_Q = 48, 30, 24, 200
rng = np.random.default_rng(SEED)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


topic = unit(rng.normal(size=(N_DOCS, DIM)))
own = unit(rng.normal(size=(N_DOCS * N_SENT, DIM)))
sent = unit(0.954 * own + 0.3 * np.repeat(topic, N_SENT, axis=0))     # sentence vectors
doc_of = np.arange(len(sent)) // N_SENT

# questions: a noisy copy of the answer sentence a; it also needs sentence a - off
q_doc = rng.integers(N_DOCS, size=N_Q)
answer = q_doc * N_SENT + rng.integers(3, N_SENT, size=N_Q)
offset = rng.integers(6, size=N_Q)
need = answer - offset
query = unit(sent[answer] + 0.2 * topic[q_doc] + 1.4 * unit(rng.normal(size=(N_Q, DIM))))
sent_rank = np.argsort(-(query @ sent.T), axis=1)                      # best sentence first


def chunks(C):
    """Non-overlapping chunks of C sentences inside each document; a chunk's vector = mean of its sentences."""
    ids = [np.arange(d * N_SENT + j, min(d * N_SENT + j + C, (d + 1) * N_SENT))
           for d in range(N_DOCS) for j in range(0, N_SENT, C)]
    return ids, unit(np.array([sent[i].mean(0) for i in ids]))


def fill(pieces, budget):
    """Add pieces (lists of sentence ids) in ranking order while they fit; the first one always goes in."""
    read = set()
    for p in pieces:
        new = [i for i in p if i not in read]
        if read and len(read) + len(new) > budget:
            break
        read.update(new)
        if len(read) >= budget:
            break
    return read


def read_set(q, method, C, w, B):
    if method == "big":
        ids, vec = chunks(C)
        return fill((ids[c] for c in np.argsort(-(vec @ query[q]))), B)
    def piece(s):
        d = doc_of[s]
        if method == "small":
            return [s]
        if method == "window":
            return list(range(max(d * N_SENT, s - w), min((d + 1) * N_SENT, s + w + 1)))
        start = d * N_SENT + (s - d * N_SENT) // C * C                   # the parent chunk
        return list(range(start, min(start + C, (d + 1) * N_SENT)))
    return fill((piece(s) for s in sent_rank[q]), B)


def answered(method, C=CHUNK, w=WINDOW, B=BUDGET):
    hits = [answer[q] in r and need[q] in r for q in range(N_Q) for r in [read_set(q, method, C, w, B)]]
    return np.mean(hits)


sizes = np.arange(2, 13)
big = [answered("big", C) for C in sizes]
parent = [answered("parent", C) for C in sizes]
small, window = answered("small"), answered("window")
first_hit_chunk = []
for C in sizes:
    ids, vec = chunks(C)
    best = np.argmax(query @ vec.T, axis=1)
    first_hit_chunk.append(np.mean([answer[q] in ids[best[q]] for q in range(N_Q)]))
windows = np.arange(6)
by_window = [answered("window", w=w) for w in windows]

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
ax[0].plot(sizes, big, "o-", color="C1", label="big chunks")
ax[0].plot(sizes, parent, "o-", color="C0", label="sentence → parent chunk")
ax[0].axhline(window, color="C2", ls="--", label=f"sentence window ±{WINDOW}")
ax[0].axhline(small, color="C3", ls="--", label="sentences alone")
ax[0].plot(sizes, first_hit_chunk, ":", color="0.4", label="first chunk contains the answer")
ax[0].axvline(CHUNK, color="k", lw=0.8, ls=":")
ax[0].set(xlabel="chunk size C (sentences)", ylabel="share of questions", ylim=(0, 1.02),
          title=f"budget {BUDGET} sentences")
ax[0].legend(fontsize=8)
ax[1].plot(windows, by_window, "o-", color="C2")
ax[1].set(xlabel="window ±w", ylabel="questions answered", ylim=(0, 1.02), title="sentence window")

print(f"answered: sentences alone {small:.0%}, big chunks {big[CHUNK - 2]:.0%}, "
      f"window ±{WINDOW} {window:.0%}, parent chunk {parent[CHUNK - 2]:.0%}")
print(f"first hit right: sentence {np.mean(sent_rank[:, 0] == answer):.0%}, "
      f"chunk of {CHUNK} {first_hit_chunk[CHUNK - 2]:.0%}")
plt.show()
