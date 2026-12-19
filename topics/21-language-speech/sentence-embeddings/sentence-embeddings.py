"""Sentence embeddings: from averages to contrastive encoders.

Word vectors from co-occurrence counts, averaged into sentence vectors in three ways: plain,
with SIF weights, and after contrastive training on pairs of paraphrases.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "trained"      # average, SIF, trained
TEMPERATURE = 0.05      # strictness of the contrastive test, 0.02 to 1
BATCH = 16              # pairs per batch, 2 to 48
STEPS = 150             # training batches
FIRST = "the chef burned the soup"
SECOND = "the broth was scorched by the cook"
DIM = 24
SEED = 5

# four topics; actors ; actions ; things. Every concept has two names
WORLD = {"medicine": "doctor physician,nurse carer,surgeon operator;treated cured,examined checked,called phoned;"
                     "patient invalid,child kid,sportsman athlete",
         "kitchen": "cook chef,guest visitor,waiter server;prepared made,tasted tried,burned scorched;"
                    "soup broth,steak meat,cake pie",
         "money": "banker financier,customer client,thief robber;stole swiped,counted tallied,hid concealed;"
                  "cash money,gold bullion,cheque draft",
         "travel": "driver chauffeur,pilot flyer,tourist traveller;missed skipped,booked reserved,filmed recorded;"
                   "train railway,plane aircraft,hotel inn"}
CONCEPTS = [[[c.split() for c in group.split(",")] for group in text.split(";")] for text in WORLD.values()]
PATTERNS = ["the A V the O", "the O was V by the A", "yesterday the A V the O", "it was the A who V the O",
            "by the A the O was V again"]
NAMES = [w for topic in CONCEPTS for group in topic for c in group for w in c]
VOCAB = NAMES + "the was by yesterday it who again".split()
ID = {w: i for i, w in enumerate(VOCAB)}
rng = np.random.default_rng(SEED)


def say(meaning):
    """One of many ways to say (topic, actor, action, thing)."""
    topic, *rest = meaning
    word = {slot: CONCEPTS[topic][g][k][rng.integers(2)] for g, (slot, k) in enumerate(zip("AVO", rest))}
    return [word.get(x, x) for x in PATTERNS[rng.integers(5)].split()]


def shares(sentences):
    """Matrix of sentences x words: how often each word occurs, divided by the length."""
    M = np.zeros((len(sentences), len(VOCAB)))
    for row, s in zip(M, sentences):
        np.add.at(row, [ID[w] for w in s if w in ID], 1 / len(s))
    return M


def unit(X): return X / np.linalg.norm(X, axis=1, keepdims=True)


# --- word vectors: words with similar neighbours get similar vectors -------
count = np.zeros((len(VOCAB), len(VOCAB)))
frequency = np.zeros(len(VOCAB))
for _ in range(3000):
    actor = rng.integers(3)                              # cooks mostly prepare, thieves mostly steal
    action = actor if rng.random() < 0.5 else rng.integers(3)
    thing = action if rng.random() < 0.5 else rng.integers(3)
    ids = [ID[w] for w in say((rng.integers(4), actor, action, thing))]
    np.add.at(frequency, ids, 1)
    for p, a in enumerate(ids):
        np.add.at(count[a], ids[:p] + ids[p + 1:], 1)
frequency /= frequency.sum()
expected = np.outer(count.sum(1), count.sum(1)) / count.sum()
ppmi = np.maximum(0, np.log(count / expected + 1e-9) + 1)
values, vectors = np.linalg.eigh(ppmi)
big = np.argsort(-np.abs(values))[:DIM]
words = vectors[:, big] * np.sqrt(np.abs(values[big]))
trained = words.copy()

# --- 72 meanings for training, 36 for the test ---------------------------
meanings = rng.permutation([(t, a, v, o) for t in range(4) for a in range(3) for v in range(3) for o in range(3)])
train, test = meanings[:72], meanings[72:]
one = [say(m) for m in test]
two = []                                                 # a second wording with at most one content word in common
for m, s in zip(test, one):
    other = say(m)
    while len(set(s) & set(other) & set(NAMES)) > 1:
        other = say(m)
    two.append(other)

# --- SIF: frequent words count less, the common direction is removed -------
sif_weight = 0.01 / (0.01 + frequency)
everything = shares([say(m) for m in meanings for _ in range(2)]) * sif_weight @ words
common = np.linalg.svd(everything, full_matrices=False)[2][0]


def encode(sentences, method):
    S = shares(sentences)
    if method == "SIF":
        X = S * sif_weight @ words
        return unit(X - np.outer(X @ common, common))
    return unit(S @ (trained if method == "trained" else words))


def found(method):
    """How often is the second wording the closest of all 36?"""
    return np.mean((encode(one, method) @ encode(two, method).T).argmax(1) == np.arange(len(test)))


# --- contrastive training of the word vectors ------------------------------
mean, var, curve = np.zeros_like(trained), np.zeros_like(trained), []
for step in range(1, STEPS + 1):
    batch = train[rng.integers(len(train), size=BATCH)]
    S = [shares([say(m) for m in batch]) for _ in range(2)]
    raw = [s @ trained for s in S]
    A, B = map(unit, raw)
    score = A @ B.T / TEMPERATURE
    p = np.exp(score - score.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    error = (p - np.eye(BATCH)) / TEMPERATURE / BATCH    # derivative of the loss in the cosines
    gradient = 0
    for s, v, u, d in [(S[0], raw[0], A, error @ B), (S[1], raw[1], B, error.T @ A)]:
        d = (d - (d * u).sum(1, keepdims=True) * u) / np.linalg.norm(v, axis=1, keepdims=True)
        gradient = gradient + s.T @ d
    mean += 0.1 * (gradient - mean)                      # Adam
    var += 0.01 * (gradient**2 - var)
    trained -= 0.02 * mean / (1 - 0.9**step) / (np.sqrt(var / (1 - 0.99**step)) + 1e-6)
    curve.append(found("trained"))

# --- compare ------------------------------------------------------------
X, Y = encode(one, METHOD), encode(two, METHOD)
cosine, topic = X @ Y.T, test[:, 0]
same = np.eye(len(test), dtype=bool)
close = (topic[:, None] == topic) & ~same
groups = {"same meaning": cosine[same], "same topic, other meaning": cosine[close],
          "other topic": cosine[topic[:, None] != topic]}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["cosine", "curve"]], figsize=(9.5, 7.5), height_ratios=[1.6, 1],
                             layout="constrained")
both = np.vstack([X, Y])
centred = both - both.mean(0)
P = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
for i in range(len(test)):
    ax["map"].plot(*P[[i, i + len(test)]].T, color="0.6", lw=1, zorder=1)
for t, name in enumerate(WORLD):
    ax["map"].scatter(*P[np.tile(topic, 2) == t].T, label=name, s=28)
ax["map"].set(title=f"36 unseen meanings, each in two wordings ({METHOD})", xlabel="principal component 1",
              ylabel="principal component 2")
ax["map"].legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
for (name, values), color in zip(groups.items(), ["C0", "C3", "0.5"]):
    ax["cosine"].hist(values, np.linspace(-1, 1, 41), density=True, alpha=0.6, label=name, color=color)
ax["cosine"].set(title="how similar are two sentences?", xlabel="cosine", yticks=[])
ax["cosine"].legend(loc="upper left")
ax["curve"].plot(range(1, STEPS + 1), curve, "C6", label="trained")
ax["curve"].axhline(found("SIF"), color="C1", label="SIF")
ax["curve"].axhline(found("average"), color="0.5", label="average")
ax["curve"].set(title="finds the paraphrase among 36", xlabel="training batches", ylim=(0, 1.05))
ax["curve"].legend(loc="lower right")

pair = [re.findall("[a-z]+", s.lower()) for s in (FIRST, SECOND)]
for method in ("average", "SIF", "trained"):
    a, b = encode(pair, method)
    print(f"{method:<8} finds the paraphrase {found(method):4.0%}   cosine of your two sentences {a @ b:.2f}")
print("mean cosine:", ", ".join(f"{name} {v.mean():.2f}" for name, v in groups.items()))
plt.show()
