"""Learned sparse retrieval: a miniature SPLADE.

Learns, for every word, which vocabulary words it should also count as. Texts stay
sparse lists of weighted words; a penalty decides how many words are kept.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PRICE = 0.01              # price of sparsity lambda: 0, 0.003, 0.01, 0.03, 0.1, 1, 1.4
EXPAND_QUERY = True       # False: document-only expansion, the query is just its words
STEPS = 500
BATCH = 16
SEED = 12
PRICES = [0, 0.003, 0.01, 0.03, 0.1, 1, 1.4]

SYNONYMS = """car automobile vehicle, doctor physician medic, movie film picture, house home residence,
child kid youngster, illness disease sickness, lawyer attorney counsel, money cash funds,
job occupation employment, buy purchase acquire, fast quick rapid, trip journey voyage, ocean sea marine,
meal dinner supper, angry furious mad, dog hound puppy, stone rock boulder, repair fix mend,
happy glad cheerful, teacher instructor tutor"""
WORDS = SYNONYMS.replace(",", "").split() + "the of and very also some".split()
IDEAS, V = 20, len(WORDS)


def write(ideas, fillers, rng):
    """One random synonym per idea, plus filler words. Word 3i, 3i+1, 3i+2 all mean idea i."""
    return np.c_[3 * ideas + rng.integers(0, 3, ideas.shape), 60 + rng.integers(0, 6, (len(ideas), fillers))]


def some_ideas(n, rng):
    return np.argsort(rng.random((n, IDEAS)), axis=1)[:, :4]


def encode(H, words, plain=False):
    """SPLADE weights: log(1 + ReLU(H)), largest vote over the words of the text. Also who voted."""
    if plain:
        weights = np.zeros((len(words), V))
        np.put_along_axis(weights, words, 1.0, axis=1)
        return weights, None
    votes = np.maximum(H[words], 0)                          # text, position, vocabulary word
    voter = np.take_along_axis(words, votes.argmax(1), 1)
    return np.log1p(votes.max(1)), voter


def train(price, expand_query):
    """Contrastive loss on (query, document) pairs plus the FLOPS penalty, minimised with Adam."""
    rng = np.random.default_rng(SEED + 1)
    H = 0.1 + 0.08 * rng.normal(size=(V, V))                 # like a pretrained model: faint guesses everywhere,
    same_idea = np.arange(V) // 3 == np.arange(V)[:, None] // 3
    same_idea[60:] = False                                   # a stronger hint for synonyms,
    H[same_idea] = 0.4 + 0.15 * rng.normal(size=same_idea.sum())
    np.fill_diagonal(H, 1.2)                                 # and every word suggests itself
    m, v = np.zeros_like(H), np.zeros_like(H)
    for step in range(1, STEPS + 1):
        ideas = some_ideas(BATCH, rng)
        q_words, d_words = write(ideas[:, :2], 1, rng), write(ideas, 3, rng)
        q, q_voter = encode(H, q_words, plain=not expand_query)
        d, d_voter = encode(H, d_words)
        also_right = (ideas[:, None, :2, None] == ideas[None, :, None]).any(-1).all(-1) & ~np.eye(BATCH, dtype=bool)
        logits = np.where(also_right, -1e9, q @ d.T)         # ignore documents that happen to be relevant too
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        error = (p - np.eye(BATCH)) / BATCH
        gq = error @ d + 2 * price * q.mean(0) / BATCH       # penalty: squared average weight of every word
        gd = error.T @ q + 2 * price * d.mean(0) / BATCH
        grad = np.zeros_like(H)
        for g, weights, voter in [(gq, q, q_voter), (gd, d, d_voter)]:
            if voter is not None:                            # only the winning vote gets the gradient
                np.add.at(grad, (voter, np.arange(V)), np.where(weights > 0, g * np.exp(-weights), 0))
        m += 0.1 * (grad - m)
        v += 0.001 * (grad**2 - v)
        H -= 0.02 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return H


# --- test collection ------------------------------------------------------
rng = np.random.default_rng(SEED)
doc_ideas = some_ideas(300, rng)
docs = write(doc_ideas, 3, rng)
query_ideas = rng.permuted(doc_ideas[rng.integers(0, 300, 80)], axis=1)[:, :2]
queries = write(query_ideas, 1, rng)
relevant = (query_ideas[:, None, :, None] == doc_ideas[None, :, None]).any(-1).all(-1)   # contains both ideas


def precision5(scores):
    return np.take_along_axis(relevant, np.argsort(-scores, axis=1, kind="stable")[:, :5], 1).mean()


def test(H, expand_query):
    D, Q = encode(H, docs)[0], encode(H, queries, plain=not expand_query)[0]
    entries = (Q > 0) @ (D > 0).sum(0)                       # length of every posting list the query opens
    return precision5(Q @ D.T), entries.mean(), (D > 0).sum(1).mean(), (Q > 0).sum(1).mean()


count = (docs[:, :, None] == np.arange(V)).sum(1)
df = (count > 0).sum(0)
idf = np.log(1 + (300 - df + 0.5) / (df + 0.5))
asks = encode(None, queries, plain=True)[0]
bm25 = precision5((asks * idf) @ (count * 2.2 / (count + 1.2)).T), (asks @ df).mean()

# --- compute and draw -----------------------------------------------------
H = train(PRICE, EXPAND_QUERY)
precision, entries, per_doc, per_query = test(H, EXPAND_QUERY)
no_overlap = relevant & ~(queries[:, None, :, None] == docs[None, :, None]).any((-1, -2))
qi, di = np.argwhere(no_overlap)[0]                          # relevant, but no shared word
q, d = encode(H, queries[[qi]], plain=not EXPAND_QUERY)[0][0], encode(H, docs[[di]])[0][0]

fig, ax = plt.subplot_mosaic([["bars", "table"], ["trade", "trade"]], figsize=(10, 8), height_ratios=[1.3, 1],
                             layout="constrained")
shown = [j for j in np.lexsort((-(q + d), -(q * d))) if q[j] + d[j] > 0][:16][::-1]
for side, weights, text in [(-1, q, queries[qi]), (1, d, docs[di])]:
    colors = ["C0" if j in text else "C1" for j in shown]
    ax["bars"].barh(range(len(shown)), side * weights[shown], color=colors)
ax["bars"].barh(0, 0, color="C1", label="added by the model")
ax["bars"].barh(0, 0, color="C0", label="word of the text")
ax["bars"].axvline(0, color="k", lw=0.8)
ax["bars"].set(yticks=range(len(shown)), yticklabels=[WORDS[j] for j in shown], title="query (left) and document (right)")
ax["bars"].legend(loc="lower left")
ax["table"].imshow(np.log1p(np.maximum(H, 0)), aspect="auto")
ax["table"].grid(False)
ax["table"].set(title="learned weights: word in the text -> word suggested", xticks=[], yticks=[])
for expand, color, name in [(True, "C0", "expand query and document"), (False, "C2", "document-only")]:
    curve = np.array([test(train(p, expand), expand)[:2] for p in PRICES])
    ax["trade"].plot(np.maximum(curve[:, 1], 10), curve[:, 0], "o-", color=color, label=name)
    last = np.inf
    for p, (y, x) in zip(PRICES, curve):
        if x < 0.85 * last:                                  # skip labels that would overlap
            last, shift = x, (0, -13 if expand else 7)
            ax["trade"].annotate(f"{p:g}", (max(x, 10), y), xytext=shift, textcoords="offset points", fontsize=7, ha="center")
ax["trade"].plot(bm25[1], bm25[0], "o", color="C3", ms=9, label="BM25")
ax["trade"].plot(max(entries, 10), precision, "ko", mfc="none", ms=12, label="your setting")
ax["trade"].set(xscale="log", xlabel="index entries read per query", ylabel="precision@5", ylim=(0, 1.1),
                title="precision against search work (labels: price of sparsity)")
ax["trade"].legend(loc="center right")

print(f"example query     {' '.join(WORDS[i] for i in queries[qi])}")
print(f"its document      {' '.join(WORDS[i] for i in docs[di])}")
print(f"precision@5       {precision:.0%}   (BM25 {bm25[0]:.0%})")
print(f"words kept        {per_doc:.1f} per document, {per_query:.1f} per query, of {V}")
print(f"index entries     {entries:.0f} per query   (BM25 {bm25[1]:.0f})")
plt.show()
