"""BERTScore and learned metrics: scoring text by meaning.

Builds a toy embedding space, computes BERTScore from it, trains a tiny learned metric on
simulated human ratings, and checks which metric orders the outputs the way people do.
"""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXAMPLE = "flipped verb"  # any key of EXAMPLES
USE_IDF = False           # down-weight common words in BERTScore
TRAINING_RATINGS = 180    # human ratings used to train the learned metric (8-180)
SEED = 12

REFERENCE = "the committee approved the new budget on tuesday after a long debate"
EXAMPLES = {
    "synonyms": "the panel passed the new budget on tuesday after a lengthy discussion",
    "flipped verb": "the committee rejected the new budget on tuesday after a long debate",
    "wrong day": "the committee approved the new budget on friday after a long debate",
    "scrambled": "the committee approved the budget new after on tuesday a debate long",
    "unrelated": "the company refused the revised plan on monday after a short meeting",
}
# one line per topic, one group of synonyms per concept: words that share a topic get similar vectors
VOCABULARY = ["committee panel board / company firm",
              "approved passed accepted endorsed / rejected refused blocked",
              "new fresh / revised updated", "budget / plan proposal", "tuesday / friday / monday",
              "long lengthy extended / short brief", "debate discussion argument / meeting session",
              "the a an / on / after following"]
SLOTS = ["the", "committee company", "approved rejected", "the", "new revised", "budget plan", "on",
         "tuesday friday monday", "after", "a", "long short", "debate meeting"]
TYPES = ["copy", "synonyms", "dropped words", "meaning error", "scrambled", "unrelated"]
rng = np.random.default_rng(SEED)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


synonyms, vector = {}, {}
for line in VOCABULARY:
    topic = unit(rng.normal(size=32))
    for group in line.split(" / "):
        concept = unit(rng.normal(size=32))
        for w in group.split():
            synonyms[w] = [s for s in group.split() if s != w]
            vector[w] = unit(0.5 * concept + 0.75 * topic + 0.15 * rng.normal(size=32) / np.sqrt(32))


def rated_example(kind):
    """A reference, a candidate with one kind of error, and a noisy human rating (0-100)."""
    ref = [rng.choice(s.split()) for s in SLOTS]
    c, k = list(ref), rng.integers(1, 4)
    if kind == "copy":
        rating = 97
    elif kind == "synonyms":                   # replace k content words
        for i in rng.permutation([i for i in (1, 2, 4, 5, 7, 10, 11) if len(synonyms[ref[i]]) > 0])[:k]:
            c[i] = rng.choice(synonyms[ref[i]])
        rating = 93 - 3 * k
    elif kind == "dropped words":
        k = rng.integers(1, 3)
        for i in sorted(rng.permutation([1, 4, 7, 10, 11])[:k], reverse=True):
            del c[i]
        rating = 78 - 12 * (k - 1)
    elif kind == "meaning error":              # the opposite verb or another day
        i, rating = [(2, 15), (7, 30)][rng.integers(2)]
        c[i] = rng.choice([w for w in SLOTS[i].split() if w != ref[i]])
    elif kind == "scrambled":                  # k swaps of neighbours
        for i in rng.integers(0, len(c) - 1, k):
            c[i], c[i + 1] = c[i + 1], c[i]
        rating = 72 - 14 * (k - 1)
    else:
        c, rating = [rng.choice(s.split()) for s in SLOTS], 8
    return c, ref, np.clip(rating + rng.normal(0, 6), 0, 100)


def contextual(tokens):
    """Mix every word vector with its neighbours, a crude version of contextual embeddings."""
    v = np.pad([vector[w] for w in tokens], ((1, 1), (0, 0)))
    return unit(v[1:-1] + 0.3 * (v[:-2] + v[2:]))


def bertscore(c, r):
    """Match every token with its most similar partner. Returns precision, recall, F1 and the similarities."""
    S = contextual(c) @ contextual(r).T
    P = np.average(S.max(axis=1), weights=[idf(w) for w in c] if USE_IDF else None)   # over candidate tokens
    R = np.average(S.max(axis=0), weights=[idf(w) for w in r] if USE_IDF else None)   # over reference tokens
    return P, R, 2 * P * R / (P + R), S


def bleu4(c, r):
    log_p = []
    for n in range(1, 5):
        a, b = (Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1)) for t in (c, r))
        hits = (a & b).total()
        log_p.append(np.log(max(hits / a.total(), 1e-12) if n == 1 else (hits + 1) / (a.total() + 1)))
    return min(1, np.exp(1 - len(r) / len(c))) * np.exp(np.mean(log_p))


def features(c, r):
    """Inputs of the learned metric, all read from the alignment of candidate and reference."""
    S = np.array([vector[w] for w in c]) @ np.array([vector[w] for w in r]).T
    content = [w not in VOCABULARY[-1].split() for w in c]
    worst_match = S.max(axis=1)[content].min()               # one badly matched content word gives an error away
    in_order = np.mean(np.diff(S.argmax(axis=1)) > 0)
    return [1, bertscore(c, r)[2], bleu4(c, r), worst_match, in_order, len(c) / len(r)]


def train(X, y):
    """Ridge regression: the weights that predict the human ratings best."""
    return np.linalg.solve(X.T @ X + 0.05 * np.eye(X.shape[1]), X.T @ y)


def kendall(x, y):
    """Share of pairs ordered the same way minus share ordered the other way."""
    agree = np.sign(x[:, None] - x) * np.sign(y[:, None] - y)
    return agree.sum() / (len(x) * (len(x) - 1))


# --- compute ------------------------------------------------------------
kinds = rng.permutation(np.repeat(TYPES, 60))
data = [rated_example(kind) for kind in kinds]
df = Counter(w for _, r, _ in data for w in set(r))          # in how many references does a word occur?


def idf(w):
    return np.log((len(data) + 1) / (df[w] + 1))


X, human = np.array([features(c, r) for c, r, _ in data]), np.array([h for *_, h in data])
Xt, yt, held_out = X[:180], human[:180], slice(180, None)    # half for training, half for the comparison
weights = train(Xt[:TRAINING_RATINGS], yt[:TRAINING_RATINGS])
metrics = {"BLEU-4": X[:, 2], "BERTScore F1": X[:, 1], "learned metric": X @ weights}
tau = {name: kendall(m[held_out], human[held_out]) for name, m in metrics.items()}
# how many ratings does the learned metric need? repeat with 40 random choices of the training ratings
sizes = np.array([8, 12, 20, 30, 40, 60, 90, 130, 180])
picks = [[rng.permutation(180)[:n] for _ in range(40)] for n in sizes]
taus = np.array([[kendall(X[held_out] @ train(Xt[p], yt[p]), human[held_out]) for p in row] for row in picks])

# --- draw ---------------------------------------------------------------
c, r = EXAMPLES[EXAMPLE].split(), REFERENCE.split()
P, R, F1, S = bertscore(c, r)
fig, ax = plt.subplot_mosaic([["match", "match", "size"], list(metrics)], figsize=(11.5, 8),
                             height_ratios=[1.25, 1], layout="constrained")
ax["match"].imshow(S, vmin=0.1, vmax=1.1, aspect="auto")
ax["match"].plot(S.argmax(axis=1), range(len(c)), "s", ms=17, mfc="none", mec="C1", mew=2,
                 label="best match of a candidate token")
ax["match"].plot(range(len(r)), S.argmax(axis=0), "o", ms=5, color="C7", label="best match of a reference token")
ax["match"].set_xticks(range(len(r)), r, rotation=40, ha="right")
ax["match"].set_yticks(range(len(c)), c)
ax["match"].set_title(f"cosine similarity of the tokens: {EXAMPLE}, BERTScore F1 = {F1:.3f}", pad=24)
ax["match"].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, borderaxespad=0.2,
                   markerscale=0.6)
ax["match"].grid(False)

ax["size"].plot(sizes, np.median(taus, axis=1), "C6", lw=2, label="learned metric (median)")
ax["size"].fill_between(sizes, *np.quantile(taus, [0.25, 0.75], axis=1), color="C6", alpha=0.2,
                        label="middle half of 40 tries")
for name, color in [("BERTScore F1", "C0"), ("BLEU-4", "0.5")]:
    ax["size"].axhline(tau[name], color=color, ls="--", label=name)
ax["size"].set(title="how many ratings does it need?", xlabel="human ratings used for training",
               ylabel="Kendall τ with humans", ylim=(0.2, 0.85))
ax["size"].legend(loc="lower right")

for name, m in metrics.items():
    for kind, color in zip(TYPES, ["C2", "C0", "C3", "C7", "C6", "0.6"]):
        show = kinds[held_out] == kind
        ax[name].scatter(m[held_out][show], human[held_out][show], s=13, color=color, label=kind)
    ax[name].set(title=f"{name}: τ = {tau[name]:.2f}", xlabel=name, ylabel="human rating", ylim=(-3, 103))
fig.legend(*ax["BLEU-4"].get_legend_handles_labels(), loc="outside lower center", ncols=6, markerscale=1.8)

print(f"{EXAMPLE}: BERTScore P / R / F1 = {P:.3f} / {R:.3f} / {F1:.3f}\n")
print(f"{'example':<14}{'BERTScore':>10}{'BLEU-4':>8}{'learned (predicted rating)':>28}")
for name, text in EXAMPLES.items():
    f = np.array(features(text.split(), r))
    print(f"{name:<14}{f[1]:>10.3f}{f[2]:>8.3f}{f @ weights:>28.0f}")
print("\nKendall tau with humans, 180 held-out ratings: " + ", ".join(f"{k} {v:.2f}" for k, v in tau.items()))
print("learned metric, median of 40 random training sets:")
print(", ".join(f"{n} ratings {t:.2f}" for n, t in zip(sizes, np.median(taus, axis=1))))
plt.show()
