"""Retrieval-augmented generation (RAG).

Ranks the chunks of a tiny fictional knowledge base for a question with keyword
search (BM25), with embeddings, and with both fused, then builds the LLM prompt.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = 0       # index into QUESTIONS, 0-7
METHOD = "hybrid"  # bm25, dense, hybrid
TOP_K = 2          # chunks passed to the LLM, 1-6

DOCS = [
    "The glimmerfish lives in the caves of Lake Orvan and glows blue at night.",
    "Lake Orvan freezes every winter; its ice is thick enough for wagons.",
    "Dr. Ilsa Moreno invented the brass compass used by Orvan sailors in 1871.",
    "The town of Pellmar exports dried apricots and wool blankets.",
    "Pellmar's annual festival honours bees with honey cakes and lantern parades.",
    "The Kestrel Bridge connects Pellmar to the island of Saro and opened in 1903.",
    "Saro island has no cars; residents travel by bicycle or ferry.",
    "The Saro ferry departs hourly from the north pier between six and ten.",
    "Orvan sailors navigated by the star Vela when compasses failed.",
    "Wool from Pellmar sheep is unusually soft because of the mountain grass.",
    "The physician who created the sailors' brass navigation tool was born in Saro.",
    "Honey cakes in Pellmar are baked with lavender and toasted almonds.",
]
QUESTIONS = [      # (question, index of the chunk that holds the answer)
    ("Where does the glimmerfish live?", 0),
    ("What does Pellmar export?", 3),
    ("When did the Kestrel Bridge open?", 5),
    ("How do people get around on Saro?", 6),
    ("Which doctor made the mariners' direction-finding instrument?", 2),
    ("What celebration features insects that make honey?", 4),
    ("What time does the boat to the island leave?", 7),
    ("Why is the fleece from the town's livestock so gentle?", 9),
]
# A toy "embedding model": words with the same meaning share one concept (= one vector dimension).
CONCEPTS = [c.split() for c in [
    "compass navigation direction-finding", "instrument tool", "invented made created make",
    "doctor physician dr", "sailors mariners", "boat ferry", "departs leave", "time hourly when opened",
    "festival celebration honours", "bees insects honey", "wool fleece", "soft gentle", "sheep livestock",
    "town pellmar", "island saro", "cars bicycle travel around", "lives live habitat caves",
    "exports export", "glimmerfish fish"]]
CONCEPT_OF = {word: i for i, words in enumerate(CONCEPTS) for word in words}
STOP_WORDS = set("the a an of in on is are and by to from its it what where which who how when why does do "
                 "people get used for at between with no or be has have every enough our".split())


def tokenize(text):
    """Lower-case words without punctuation, stop words and most plural endings."""
    text = re.sub(r"'s\b", "", text.lower())
    words = [w for w in re.sub(r"[?;,.']", " ", text).split() if w not in STOP_WORDS]
    return [w[:-1] if w.endswith("s") and len(w) > 4 and w not in CONCEPT_OF else w for w in words]


def bm25(question, k1=1.2, b=0.75):
    """Keyword score: rare shared words count more; repeats and long chunks count less."""
    scores = np.zeros(len(DOCS))
    for word in tokenize(question):
        count = np.array([d.count(word) for d in doc_tokens])
        n_docs = (count > 0).sum()
        idf = np.log(1 + (len(DOCS) - n_docs + 0.5) / (n_docs + 0.5))
        scores += idf * count * (k1 + 1) / (count + k1 * (1 - b + b * lengths / lengths.mean()))
    return scores


def embed(words):
    """Unit vector of concept counts; the last dimension collects all unknown words."""
    v = np.zeros(len(CONCEPTS) + 1)
    for w in words:
        v[CONCEPT_OF.get(w, -1)] += 1 if w in CONCEPT_OF else 0.15
    return v / np.linalg.norm(v)


def ranks(scores):
    """1 = best. Ties keep the storage order."""
    r = np.empty(len(scores), int)
    r[np.argsort(-scores.round(12), kind="stable")] = np.arange(1, len(scores) + 1)
    return r


def retrieve(question, method):
    if method == "bm25":
        return bm25(question)
    if method == "dense":                      # cosine similarity (all vectors have length 1)
        return doc_vectors @ embed(tokenize(question))
    # reciprocal rank fusion: ignore the raw scores, reward being near the top of either list
    return sum(1 / (60 + ranks(retrieve(question, m))) for m in ("bm25", "dense"))


# --- index, retrieve, build the prompt ----------------------------------
doc_tokens = [tokenize(d) for d in DOCS]
lengths = np.array([len(d) for d in doc_tokens])
doc_vectors = np.array([embed(d) for d in doc_tokens])

question, gold = QUESTIONS[QUESTION]
scores = retrieve(question, METHOD)
rank = ranks(scores)
order = np.argsort(rank)
top = order[:TOP_K]
context = "\n".join(f"[{i}] {DOCS[d]}" for i, d in enumerate(top, 1))
prompt = (f"Answer the question using only the context. Cite sources as [n].\n\nContext:\n{context}\n\n"
          f"Question: {question}\nAnswer:")

ks = np.arange(1, 7)
gold_ranks = {m: np.array([ranks(retrieve(q, m))[g] for q, g in QUESTIONS])
              for m in ("bm25", "dense", "hybrid")}
recall = {m: [(r <= k).mean() for k in ks] for m, r in gold_ranks.items()}

# --- draw ---------------------------------------------------------------
fig, (ax, right) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.6, 1], layout="constrained")
width = np.maximum(0.01, scores[order] / (scores.max() or 1))
color = ["C1" if d == gold else "C0" if i < TOP_K else "0.8" for i, d in enumerate(order)]
ax.barh(np.arange(1, len(DOCS) + 1), width, 0.75, color=color)
for i, d in enumerate(order, 1):
    ax.text(1.03, i, ("★ " if d == gold else "") + DOCS[d], va="center", fontsize=9,
            color="k" if i <= TOP_K else "0.45")
ax.axhline(TOP_K + 0.5, color="k", ls="--", lw=1.2)
ax.grid(False)
ax.set(title=f"{question}\n({METHOD}; ★ = chunk with the answer; above the line = sent to the LLM)",
       xlim=(0, 3.2), ylim=(len(DOCS) + 0.6, 0.4), xticks=[0, 1], yticks=range(1, len(DOCS) + 1),
       ylabel="rank")
ax.set_xlabel("score / best score", loc="left")
for m, c in [("bm25", "C3"), ("dense", "C2"), ("hybrid", "C0")]:
    right.plot(ks, recall[m], "o-", color=c, lw=3 if m == METHOD else 1.6, label=m)
right.axvline(TOP_K, color="k", ls=":", lw=1)
right.set(title=f"Recall@k over {len(QUESTIONS)} questions", xlabel="chunks retrieved k",
          ylabel="recall", ylim=(0, 1.05))
right.legend(loc="lower right")

print(prompt + "\n")
print(f"gold chunk retrieved?   {'yes' if gold in top else 'no (the LLM cannot answer faithfully)'}")
print(f"gold rank               {rank[gold]}")
print(f"prompt context length   {sum(len(DOCS[d].split()) for d in top)} words")
for m, r in gold_ranks.items():
    print(f"gold ranks, {m:<12}{r}   recall@{TOP_K} {recall[m][TOP_K - 1]:.0%}")
plt.show()
