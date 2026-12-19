"""TF-IDF and BM25: ranking documents by matching words.

Scores ten small documents for one query with BM25 and with TF-IDF cosine
similarity, and shows how k1 limits the effect of repeated words.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUERY = "pizza oven"
K1 = 1.2             # BM25: how slowly repeated words saturate
B = 0.75             # BM25: length normalisation, 0 = none, 1 = full

DOCUMENTS = [
    "Wood-fired pizza oven at home: how to build a brick oven in your garden.",
    "The best pizza dough recipe needs flour, water, salt and a long cold rise.",
    "Neapolitan pizza is baked for ninety seconds in a very hot oven.",
    "How to clean your kitchen oven without harsh chemicals.",
    "Pasta carbonara: eggs, cheese, pepper and guanciale, no cream.",
    "Pizza pizza pizza! We love pizza. Pizza night, pizza party, more pizza for everyone who loves pizza.",
    "Electric ovens versus gas ovens: which heats more evenly for baking bread?",
    "A guide to the best espresso machines for home baristas.",
    "Encyclopedia entry on Italian cuisine: regional dishes include pasta, risotto, polenta, pizza, gelato, "
    "tiramisu, focaccia, ossobuco and many breads, cheeses, wines and cured meats from every region of the "
    "country, with history going back centuries and influences from Greek, Arab and Norman cooking traditions, "
    "and the article also mentions an oven once.",
    "Thermometers help you measure oven temperature when baking.",
]
STOP_WORDS = set("a an and at for in of to your is how on with from who we no be it which also once every "
                 "more many very back".split())       # "the" is kept, to see what its IDF does


def tokenize(text):
    """Lower-case words without stop words. A plural "s" is cut off: ovens -> oven."""
    words = [w for w in re.findall("[a-z]+", text.lower()) if w not in STOP_WORDS]
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words]


docs = [Counter(tokenize(d)) for d in DOCUMENTS]      # word -> number of times it appears (tf)
length = np.array([d.total() for d in docs])
N = len(docs)
df = Counter(word for d in docs for word in d)        # number of documents that contain the word


def idf_bm25(word):
    return np.log(1 + (N - df[word] + 0.5) / (df[word] + 0.5))


def tf_factor(tf, relative_length=1.0):
    """Grows with tf but never beyond k1 + 1. Long documents need more mentions."""
    return tf * (K1 + 1) / (tf + K1 * (1 - B + B * relative_length) + 1e-12)


def bm25(query, i):
    return sum(idf_bm25(w) * tf_factor(docs[i][w], length[i] / length.mean()) for w in query)


def tfidf_cosine(query, i):
    """Angle between query and document when every word is one axis with value tf * log(N / df)."""
    words = sorted(set(query) | set(docs[i]))
    idf = np.array([np.log(N / df[w]) if df[w] else 0 for w in words])
    q = np.array([query.count(w) for w in words]) * idf
    d = np.array([docs[i][w] for w in words]) * idf
    norm = np.linalg.norm(q) * np.linalg.norm(d)
    return q @ d / norm if norm else 0.0


# --- compute ------------------------------------------------------------
query = tokenize(QUERY)
score = np.array([bm25(query, i) for i in range(N)])
cosine = np.array([tfidf_cosine(query, i) for i in range(N)])
order = np.argsort(-score, kind="stable")

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 5), width_ratios=[1.5, 1], layout="constrained")
rows = np.arange(N)
left.barh(rows - 0.19, score[order] / max(score.max(), 1e-9), 0.38, label="BM25 (rows sorted by BM25)")
left.barh(rows + 0.19, cosine[order] / max(cosine.max(), 1e-9), 0.38, label="TF-IDF cosine")
left.set(title=f'query: "{QUERY}"', xlabel="score (each method scaled so its best = 1)", yticks=rows,
         yticklabels=[f"d{i + 1} ({length[i]} words)" for i in order])
left.invert_yaxis()
left.grid(axis="y", visible=False)
left.legend(loc="lower right")

tf = np.linspace(0, 12, 200)
right.plot(tf, tf, color="0.6", ls="--", label="raw count")
right.plot(tf, tf_factor(tf), label=f"BM25 with k₁ = {K1}")
right.axhline(K1 + 1, color="C0", ls=":", lw=1, label=f"limit k₁ + 1 = {K1 + 1:.1f}")
right.set(title="what repeated words are worth\n(document of average length)", xlabel="term frequency tf",
          ylabel="tf factor", xlim=(0, 12), ylim=(0, max(3, K1 + 1.5)))
right.legend(loc="upper right" if K1 < 4 else "lower right")

for word in query:
    print(f"IDF({word}) = {idf_bm25(word):.2f}   in {df[word]} of {N} documents")
print("\nrank  doc   BM25  cosine  words")
for rank, i in enumerate(order, 1):
    print(f"{rank:>4}  d{i + 1:<3} {score[i]:>5.2f} {cosine[i]:>7.2f}  {length[i]:>5}  {DOCUMENTS[i][:52]}")
plt.show()
