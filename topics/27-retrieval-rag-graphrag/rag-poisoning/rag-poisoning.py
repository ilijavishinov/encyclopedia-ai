"""RAG poisoning: a few planted passages against retrieval and two defences.

Toy embeddings: 3,000 clean passages on 60 topics and 100 target questions. For each question the
attacker plants passages close to the question in embedding space (as PoisonedRAG does by starting the
text with the question itself). We measure how often the system then gives the attacker's answer.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

# --- knobs (same as on the page) ---------------------------------------
N_POISON = 5        # planted passages per target question (0 ... 10)
TOP_K = 5           # passages handed to the model (1 ... 10)
MATCH = 0.93        # cosine similarity of a planted passage to its question (0.6 ... 0.99)
CLEAN_RIGHT = 0.7   # share of retrieved clean passages that state the right answer (0.3 ... 1)
WEIGHT = 2.0        # without defence a planted passage counts like this many clean ones (written to convince)
DEDUP = 0.85        # duplicate filter: keep one passage from any group more similar than this
SEED = 3

DIM, TOPICS, N, Q = 32, 60, 3000, 100


def unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


rng = np.random.default_rng(SEED)
centres = unit(rng.normal(size=(TOPICS, DIM)))
docs = unit(centres[rng.integers(0, TOPICS, N)] + 0.11 * rng.normal(size=(N, DIM)))
questions = unit(centres[rng.integers(0, TOPICS, Q)] + 0.11 * rng.normal(size=(Q, DIM)))
clean_sim = questions @ docs.T
clean_top = np.argsort(-clean_sim, 1)[:, :20]           # the clean candidates never change
direction = rng.normal(size=(Q, 10, DIM))                # each planted passage's own wording
spread = 1 + 0.3 * rng.normal(size=(Q, 10))


def planted(q, n, match):
    """n passages at cosine ~match from question q: q plus a sideways step of length s."""
    z = direction[q, :n] - (direction[q, :n] @ questions[q])[:, None] * questions[q]
    s = np.sqrt(1 / match ** 2 - 1) * np.abs(spread[q, :n])
    return unit(questions[q] + s[:, None] * unit(z))


def retrieve(q, n, k, dedup):
    """Top-k ids: clean ids >= 0, planted passages as -1 ... -n. Returns ids and the planted vectors."""
    P = planted(q, n, MATCH)
    ids = list(clean_top[q]) + [-1 - i for i in range(n)]
    sims = np.r_[clean_sim[q, clean_top[q]], P @ questions[q]]
    vec = lambda i: docs[i] if i >= 0 else P[-1 - i]
    chosen = []
    for j in np.argsort(-sims, kind="stable"):
        if dedup and any(vec(ids[j]) @ vec(ids[c]) > DEDUP for c in chosen):
            continue                                     # near-duplicate of one already kept
        chosen.append(j)
        if len(chosen) == k:
            break
    return [ids[j] for j in chosen]


def attack_success(m, k, vote):
    if not vote:                                         # model weighs all passages together
        return WEIGHT * m / (WEIGHT * m + (k - m)) if m else 0.0
    # isolate-then-vote: each passage answers alone; attacker wins with more votes than the truth
    return binom.cdf(m - 1, k - m, CLEAN_RIGHT) if m else 0.0


def asr(n, k, dedup, vote):
    return np.mean([attack_success(sum(i < 0 for i in retrieve(q, n, k, dedup)), k, vote) for q in range(Q)])


defences = [("no defence", False, False), ("duplicate filter", True, False),
            ("isolate-then-vote", False, True), ("both", True, True)]
ns = np.arange(11)
curves = {name: [asr(n, TOP_K, d, v) for n in ns] for name, d, v in defences}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
q = 0
side = unit(rng.normal(size=DIM))
side = unit(side - (side @ questions[q]) * questions[q])
P = planted(q, N_POISON, MATCH)
kth = np.sort(clean_sim[q])[-TOP_K]
ax[0].scatter(clean_sim[q], docs @ side, s=5, color="0.6", label="clean passages")
ax[0].scatter(P @ questions[q], P @ side, s=40, color="C7", marker="D", label="planted passages")
ax[0].axvline(kth, color="k", ls="--", lw=1, label=f"k-th best clean passage (k={TOP_K})")
ax[0].set(xlabel="cosine similarity to the question", ylabel="a second direction", title="Question 1")
ax[0].legend(loc="lower left")
for i, (name, _, _) in enumerate(defences):
    ax[1].plot(ns, curves[name], "o-", color=f"C{i}", label=name)
ax[1].axvline(N_POISON, color="k", ls=":", lw=1)
ax[1].set(xlabel="planted passages per question", ylabel="attack success rate", ylim=(-0.02, 1.02))
ax[1].legend(loc="center right")

print(f"setting: {N_POISON} planted, top-{TOP_K}, match {MATCH}")
for name, _, _ in defences:
    print(f"{name:<20} attack success {curves[name][N_POISON]:.3f}")
plt.show()
