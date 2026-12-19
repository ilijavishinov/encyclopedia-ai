"""Latent semantic analysis (LSA).

Factors a word-by-document table with the SVD, keeps a few dimensions, and shows that
a query then matches documents it shares no word with.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
COLLECTION = "memo titles"      # any key of COLLECTIONS
K = 2                           # dimensions kept
WEIGHT = "counts"               # counts, tf-idf, log-entropy

COLLECTIONS = {                 # name: (query, two words to compare, documents)
    "memo titles": ("human computer interaction", "human user", """Human machine interface for ABC computer applications
        A survey of user opinion of computer system response time
        The EPS user interface management system
        System and human system engineering testing of EPS
        Relation of user perceived response time to error measurement
        The generation of random, binary, ordered trees
        The intersection graph of paths in trees
        Graph minors IV: Widths of trees and well-quasi-ordering
        Graph minors: A survey"""),        # Deerwester et al. (1990)
    "cars and ships": ("car", "car automobile", """car engine and wheel repair
        automobile engine and wheel parts
        automobile driver on the road
        car driver on the road
        truck driver and truck engine
        wheel of a truck on the road
        ship captain on the ocean
        boat captain in the harbour
        ship in the harbour
        boat on the ocean
        ocean storm near the harbour"""),
    "two banks": ("bank", "bank river", """bank raises interest on money
        money and a loan from the bank
        loan interest and more money
        river bank under water
        fish in the river water
        boat on the river near the bank
        interest on the loan
        fish near the boat"""),
}
STOP = set("a an the of for and in on to iv with from by is at near more under".split())


def words(text): return [w for w in re.findall("[a-z]+", text.lower()) if w not in STOP]


def weigh(counts):
    """Words that are spread over all documents should count less."""
    n = counts.shape[1]
    if WEIGHT == "tf-idf":
        return counts * np.log(n / (counts > 0).sum(1, keepdims=True))
    if WEIGHT == "log-entropy":
        p = counts / counts.sum(1, keepdims=True)
        information = 1 + (p * np.log(np.where(p > 0, p, 1))).sum(1, keepdims=True) / np.log(n)
        return np.log1p(counts) * information
    return counts


def cosine(a, B):
    """Cosine of the angle between a and every column of B."""
    return a @ B / np.maximum(np.linalg.norm(a) * np.linalg.norm(B, axis=0), 1e-12)


# --- compute ------------------------------------------------------------
query, pair, text = COLLECTIONS[COLLECTION]
documents = [d.strip() for d in text.splitlines()]
tokens = [words(d) for d in documents]
terms = [w for w in dict.fromkeys(sum(tokens, [])) if sum(w in t for t in tokens) > 1]    # in at least two documents
X = weigh(np.array([[t.count(w) for t in tokens] for w in terms], float))

U, S, Vt = np.linalg.svd(X, full_matrices=False)
flip = np.sign(Vt[np.arange(len(S)), abs(Vt).argmax(1)])         # the sign of a dimension is arbitrary: fix it
U, Vt = U * flip, Vt * flip[:, None]
k = min(K, len(S))
rebuilt = U[:, :k] * S[:k] @ Vt[:k]

q = np.array([words(query).count(w) for w in terms], float)
keyword_match = cosine(q, X)
lsa_match = cosine(q @ U[:, :k], S[:k, None] * Vt[:k])           # query and documents in the k-dimensional space
i, j = [terms.index(w) for w in pair.split()]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["table", "rebuilt"], ["search", "map"]], figsize=(10.5, 8), layout="constrained")
names = [f"d{n + 1}" for n in range(len(documents))]
for key, A, title in [("table", X, "the table"), ("rebuilt", rebuilt, f"rebuilt from {k} dimensions")]:
    ax[key].imshow(A, cmap="RdBu_r", vmin=-1.6 * X.max(), vmax=1.6 * X.max(), aspect="auto")
    for (r, c), v in np.ndenumerate(A):
        if abs(v) >= 0.05:
            ax[key].text(c, r, f"{v:.1f}" if key == "rebuilt" or WEIGHT != "counts" else f"{v:.0f}", ha="center", va="center",
                         fontsize=8)
    ax[key].set_xticks(range(len(names)), names)
    ax[key].set_yticks(range(len(terms)), terms)
    ax[key].set_title(title)
    ax[key].grid(False)
y = np.arange(len(documents))
ax["search"].barh(y - 0.2, keyword_match, 0.38, color="C3", label="keyword match")
ax["search"].barh(y + 0.2, lsa_match, 0.38, color="C0", label="LSA match")
ax["search"].set_yticks(y, [f"{n}  {d[:26]}…" if len(d) > 27 else f"{n}  {d}" for n, d in zip(names, documents)], fontsize=8)
ax["search"].invert_yaxis()
ax["search"].set(title=f'search: "{query}"', xlabel="cosine with the query")
ax["search"].legend()
m = ax["map"]
for points, labels, color in [((U * S)[:, :2], terms, "C2"), ((S[:, None] * Vt)[:2].T, names, "C1")]:
    m.scatter(*points.T, color=color, s=30 if color == "C1" else 14)
    for p, label in zip(points, labels):
        m.annotate(label, p, xytext=(-9, -11) if color == "C1" else (5, 3), textcoords="offset points",
                   fontsize=8.5, color=color if color == "C1" else "k")
limits = m.axis()
direction = (q @ U)[:2] / np.linalg.norm((q @ U)[:2])
m.plot([0, 9 * direction[0]], [0, 9 * direction[1]], "C7--", label="direction of the query")
m.axis(limits)
m.set(title="words (green) and documents (orange)", xlabel="dimension 1", ylabel="dimension 2")
m.legend()

print("singular values   ", np.round(S, 2))
print(f"variation kept     {(S[:k]**2).sum() / (S**2).sum():.0%} with k = {k}")
print("keyword match     ", np.round(keyword_match, 2))
print("LSA match         ", np.round(lsa_match + 0.0, 2))
before, after = np.corrcoef(X)[i, j], np.corrcoef(rebuilt)[i, j]
print(f"{pair.replace(' ', ' ~ ')}: correlation {before:.2f} in the table, {after:.2f} after LSA")
plt.show()
