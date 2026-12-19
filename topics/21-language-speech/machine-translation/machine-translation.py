"""Machine translation: from word alignment to neural networks.

Learns a German-English word table from 30 sentence pairs with EM (IBM Model 1), adds a
language model of English word pairs, and searches for the best translation.
"""
from collections import Counter, defaultdict
from math import exp, log

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ITERATIONS = 10       # rounds of EM
TRAINING_PAIR = 5     # training pair whose alignment is drawn (0 to 29)
TRANSLATE = 0         # test sentence to translate (0 to 7)
LM_WEIGHT = 1.0       # weight of the language model, 0 to 2
JUMP_COST = 0.3       # price of jumping to another position in the German sentence

TRAIN = """das Haus ist klein|the house is small;das Buch ist alt|the book is old;ein kleines Haus|a small house
das kleine Buch|the small book;ich habe ein Haus|i have a house;ich habe das Buch gelesen|i have read the book
du hast ein Buch|you have a book;du hast das Haus gesehen|you have seen the house
ich habe einen Hund gesehen|i have seen a dog;der Hund ist alt|the dog is old;der Hund schläft|the dog sleeps
die Katze schläft|the cat sleeps;die Katze ist klein|the cat is small;ich habe die Katze gesehen|i have seen the cat
du hast den Hund gekauft|you have bought the dog;ich habe ein Buch gekauft|i have bought a book
wir haben das Haus gekauft|we have bought the house;wir haben die Zeitung gelesen|we have read the newspaper
die Zeitung ist alt|the newspaper is old;er hat einen Hund|he has a dog;der Mann schläft|the man sleeps
der Mann hat das Buch gelesen|the man has read the book;wir haben den Mann gesehen|we have seen the man
die Frau ist alt|the woman is old;die Frau hat eine Katze|the woman has a cat;ich bin alt|i am old
du bist klein|you are small;wir sind alt|we are old;er ist klein|he is small
er hat eine Zeitung gekauft|he has bought a newspaper"""
TEST = """ich habe die Zeitung gelesen|i have read the newspaper;der Mann hat ein Haus gekauft|the man has bought a house
die Frau hat den Hund gesehen|the woman has seen the dog;du hast eine Katze|you have a cat
wir haben das Buch gesehen|we have seen the book;das Haus ist alt|the house is old
er hat die Katze gekauft|he has bought the cat;die Frau schläft|the woman sleeps"""


def read(text): return [tuple(side.split() for side in pair.split("|")) for pair in text.replace("\n", ";").split(";")]


# --- translation model: t[english][german], learned by EM ----------------
def normalise(rows): return {e: {f: c / sum(r.values()) for f, c in r.items()} for e, r in rows.items()}


def em_step(t, pairs):
    """Share out each German word among the English words of its sentence, then recount."""
    shares = defaultdict(Counter)
    for german, english in pairs:
        for f in german:
            total = sum(t[e][f] for e in english)
            for e in english:
                shares[e][f] += t[e][f] / total
    return normalise(shares)


train, test = read(TRAIN), read(TEST)
together = defaultdict(Counter)
for german, english in train:
    for e in english:
        together[e].update({f: 1 for f in german})
german_words = {f for german, _ in train for f in german}
table = {e: {f: 1 / len(german_words) for f in row} for e, row in together.items()}     # no opinion: all equal
history = [table]
for _ in range(ITERATIONS):
    table = em_step(table, train)
    history.append(table)

# --- language model: pairs of neighbouring English words -----------------
single, pair, before = Counter(), Counter(), Counter()
for _, english in train:
    s = ["<s>", *english, "</s>"]
    single.update(s[1:])
    before.update(s[:-1])
    pair.update(zip(s, s[1:]))


def lm(previous, word):
    return log(0.9 * pair[previous, word] / max(before[previous], 1) + 0.1 * (single[word] + 0.1) / (single.total() + 3))


def decode(german, lm_weight, jump_cost, beam=20):
    """Build the English sentence word by word and keep the best partial translations."""
    options = []
    for f in german:
        ranked = sorted(((row.get(f, 0), e) for e, row in table.items()), reverse=True)[:5]
        options.append([(e, log(p)) for p, e in ranked if p > 1e-4])
    states = [(0.0, [], [])]                            # score, English words, German positions used
    for n in range(len(german)):
        longer = {}
        for score, words, used in states:
            for j in set(range(len(german))) - set(used):
                jump = jump_cost * abs(j - (used[-1] if used else -1) - 1)
                for e, logp in options[j]:
                    fluency = lm(words[-1] if words else "<s>", e) + (lm(e, "</s>") if n == len(german) - 1 else 0)
                    new = (score + logp - jump + lm_weight * fluency, words + [e], used + [j])
                    key = (frozenset(new[2]), j, tuple(new[1]))
                    if key not in longer or longer[key][0] < new[0]:
                        longer[key] = new
        states = sorted(longer.values(), key=lambda s: -s[0])[:beam]
    return states


def bleu(outputs, references):
    """Corpus BLEU-4: shared word runs of length 1 to 4, pooled over all sentences."""
    def runs(s, n): return Counter(tuple(s[i:i + n]) for i in range(len(s) - n + 1))
    logs = []
    for n in range(1, 5):
        hits = sum((runs(o, n) & runs(r, n)).total() for o, r in zip(outputs, references))
        logs.append(log(hits / sum(runs(o, n).total() for o in outputs)) if hits else -np.inf)
    ratio = sum(map(len, references)) / sum(map(len, outputs))
    return min(1, exp(1 - ratio)) * np.exp(np.mean(logs))


def translate_all(weight):
    outputs = [decode(german, weight, JUMP_COST)[0][1] for german, _ in test]
    return bleu(outputs, [r for _, r in test]), sum(o == r for o, (_, r) in zip(outputs, test))


# --- compute ------------------------------------------------------------
weights = np.arange(0, 2.01, 0.2)
curve = [translate_all(w)[0] for w in weights]
score, right = translate_all(LM_WEIGHT)
german, reference = test[TRANSLATE]
candidates = decode(german, LM_WEIGHT, JUMP_COST)
best = candidates[0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["share", "learn"], ["move", "move"], ["bleu", "bleu"]], figsize=(9.5, 9),
                             height_ratios=[1.4, 0.7, 0.9], layout="constrained")
g, e = train[TRAINING_PAIR]
share = np.array([[table[b][a] / sum(table[c][a] for c in e) for b in e] for a in g])
ax["share"].imshow(share, vmin=0, vmax=1.4, aspect="auto")
for (i, j), v in np.ndenumerate(share):
    ax["share"].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
ax["share"].set_xticks(range(len(e)), e)
ax["share"].set_yticks(range(len(g)), g)
ax["share"].xaxis.tick_top()
ax["share"].grid(False)
ax["share"].set_title(f"who translates whom after {ITERATIONS} iterations")
for word in e:
    partner = g[share[:, e.index(word)].argmax()]
    ax["learn"].plot([t[word][partner] for t in history], lw=2, label=f"{word} → {partner}")
ax["learn"].set(title="probability of the best partner", xlabel="EM iteration", ylim=(0, 1.05))
ax["learn"].legend()
for i, j in enumerate(best[2]):
    ax["move"].plot([j, i], [0.8, 0.2], color="0.7" if i == j else "C6", lw=2)
    ax["move"].text(j, 0.88, german[j], ha="center", fontsize=12)
    ax["move"].text(i, 0.04, best[1][i], ha="center", fontsize=12, color="C5" if best[1] == reference else "C7")
ax["move"].set(xlim=(-0.5, len(german) - 0.5), ylim=(0, 1), title="translation (purple = the word moved)")
ax["move"].axis("off")
ax["bleu"].plot(weights, curve, lw=2.5)
ax["bleu"].plot(LM_WEIGHT, score, "ko", ms=8)
ax["bleu"].set(title="quality on the 8 unseen sentences", xlabel="language model weight", ylabel="BLEU", ylim=(0, 1.05))

print("German:     ", " ".join(german))
for s, words, _ in candidates[:3]:
    print(f"{s:7.1f}      {' '.join(words)}")
print("human:      ", " ".join(reference))
print(f"BLEU {score:.2f}, {right} of {len(test)} translations perfect")
print("book produces:", ", ".join(f"{f} {p:.2f}" for f, p in sorted(table["book"].items(), key=lambda x: -x[1])[:3]))
plt.show()
