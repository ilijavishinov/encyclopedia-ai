"""Evaluating RAG systems: which half of the pipeline failed?

Simulates a retriever and a generator on 40 questions, checks every chunk and every claim,
and computes context precision, context recall, faithfulness and answer correctness.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUALITY = 1.5         # how well relevant chunks stand out for the retriever (0 to 3)
K = 4                 # chunks passed to the generator (1 to 10)
STALE = 0.2           # share of facts that also have an outdated chunk (0 to 0.6)
GENERATOR = "guess"   # when the context lacks a fact: "guess" from memory, or "abstain"
QUESTIONS = 40
SEED = 1

POOL = 30             # chunks in the database per question
MEMORY_RIGHT = 0.45   # a guess from the model's own memory is right this often
GARBLED = 0.02        # each on-topic distractor garbles a supported fact this often
SHOWN = 12            # questions drawn in the upper panel


def make_question(rng):
    """1 to 3 needed facts; a pool of chunks (kind, fact), sorted by the retriever's score."""
    facts = int(rng.integers(1, 4))
    chunks = [("gold", f) for f in range(facts)]
    chunks += [("stale", f) for f in range(facts) if rng.random() < STALE]
    while len(chunks) < POOL:                       # fill up with distractors
        chunks.append(("near" if rng.random() < 0.3 else "far", None))
    relevance = {"gold": QUALITY, "stale": QUALITY, "near": 0.45 * QUALITY, "far": -0.5}
    score = [relevance[kind] + rng.normal() for kind, _ in chunks]
    ranked = [chunks[i] for i in np.argsort(score)[::-1]]
    return {"facts": facts, "ranked": ranked, "memory": rng.random(facts), "garble": rng.random(facts)}


def generate(question, k):
    """The generator: one claim per fact, as (right, supported by the context), or None if left out."""
    context = question["ranked"][:k]
    distractors = sum(kind == "near" for kind, _ in context)
    claims = []
    for f in range(question["facts"]):
        versions = [kind for kind, fact in context if fact == f]    # in rank order
        if versions and versions[0] == "gold":
            garbled = question["garble"][f] < GARBLED * distractors
            claims.append((not garbled, not garbled))
        elif versions:
            claims.append((False, True))            # copies the outdated chunk: faithful but wrong
        elif GENERATOR == "guess":
            claims.append((bool(question["memory"][f] < MEMORY_RIGHT), False))
        else:
            claims.append(None)
    return claims


def evaluate(question, k):
    """The four metrics of one question."""
    relevant = np.array([kind == "gold" for kind, _ in question["ranked"][:k]])
    precision_at = np.cumsum(relevant) / np.arange(1, k + 1)
    precision = precision_at[relevant].mean() if relevant.any() else 0.0
    recall = relevant.sum() / question["facts"]     # every fact has exactly one gold chunk

    claims = [c for c in generate(question, k) if c is not None]
    right = sum(c[0] for c in claims)
    faithfulness = sum(c[1] for c in claims) / len(claims) if claims else np.nan
    wrong, missed = len(claims) - right, question["facts"] - right
    correctness = 2 * right / (2 * right + wrong + missed)          # F1 over facts
    return precision, recall, faithfulness, correctness


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
questions = [make_question(rng) for _ in range(QUESTIONS)]
NAMES = ["context precision", "context recall", "faithfulness", "answer correctness"]
ks = np.arange(1, 11)
scores = np.full((len(ks), 4), 1.0)
for i, k in enumerate(ks):
    table = np.array([evaluate(q, k) for q in questions])
    for m in range(4):
        known = table[np.isfinite(table[:, m]), m]  # no claims = no faithfulness score
        if len(known):
            scores[i, m] = known.mean()
claims = [c for q in questions for c in generate(q, K) if c is not None]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 9), height_ratios=[1.35, 1], layout="constrained")
CHUNK = {"gold": ("C2", 1, "chunk with a needed fact"), "stale": ("C3", 1, "outdated version of a fact"),
         "near": ("0.5", 0.6, "on-topic distractor"), "far": ("0.9", 1, "off-topic chunk")}
CLAIM = {(True, True): ("o", "C2", "claim: right and supported"), (True, False): ("o", "C0", "right, but from memory"),
         (False, True): ("o", "C3", "supported but wrong (outdated)"), (False, False): ("x", "C7", "unsupported and wrong"),
         None: ("o", "none", "fact left out")}
for row, q in enumerate(questions[:SHOWN]):
    for rank, (kind, _) in enumerate(q["ranked"][:K]):
        top.barh(row, 0.88, 0.76, left=rank + 0.06, color=CHUNK[kind][0], alpha=CHUNK[kind][1])
    for f, claim in enumerate(generate(q, K)):
        marker, color, _ = CLAIM[claim]
        top.plot(K + 1.2 + 0.6 * f, row, marker, ms=9, color=color, mew=2.2, mec="0.5" if claim is None else color)
handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=a, label=name) for c, a, name in CHUNK.values()]
handles += [plt.Line2D([], [], ls="", marker=m, color=c, mec="0.5" if c == "none" else c, mew=2, label=name)
            for m, c, name in CLAIM.values()]
top.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=3)
top.set_yticks(range(SHOWN), [f"Q{i + 1}" for i in range(SHOWN)])
top.set_xticks(np.r_[np.arange(K) + 0.5, K + 1.8], [*range(1, K + 1), "answer claims"])
top.set(xlim=(0, K + 3), ylim=(SHOWN - 0.4, -0.6), title=f"retrieved chunks by rank (k = {K}) and the claims in the answer")
top.grid(False)

for m, color in enumerate(["C6", "C2", "C0", "C1"]):
    bottom.plot(ks, scores[:, m], "o-", ms=4, color=color, label=NAMES[m])
bottom.axvline(K, color="k", lw=1, ls="--")
bottom.set(xlabel="chunks passed to the generator k", ylabel=f"mean over {QUESTIONS} questions",
           ylim=(0, 1.02), xticks=ks)
bottom.legend(loc="lower right", ncols=2)

print(f"retriever quality {QUALITY}, k = {K}, {STALE:.0%} outdated facts, generator: {GENERATOR}")
for name, value in zip(NAMES, scores[K - 1]):
    print(f"{name:<32}{value:.1%}")
copied = np.mean([supported and not right for right, supported in claims]) if claims else 0.0
print(f"{'claims that copy outdated text':<32}{copied:.1%}")
plt.show()
