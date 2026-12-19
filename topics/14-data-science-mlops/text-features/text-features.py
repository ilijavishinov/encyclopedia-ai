"""Text features: bag of words, n-grams & hashing.

Turns short invented film reviews into sparse rows in three ways, trains a logistic
regression on them, and shows what hashing into fewer columns costs.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REVIEW = "the plot was not awful"
FEATURES = "words"       # words, pairs (words + word pairs), letters (groups of 3 to 5 characters)
TYPOS = 0.0              # share of opinion words with a typo
TRAIN, TEST, EPOCHS = 400, 1000, 12
SEED = 1

GOOD = ["great", "lovely", "brilliant", "funny", "charming", "clever"]
BAD = ["awful", "boring", "dull", "terrible", "clumsy", "stupid"]
NOUNS = ["film", "plot", "acting", "music", "ending", "dialogue"]
FILLERS = ["we saw it on friday", "my sister bought the tickets", "it runs for two hours",
           "the cinema was full", "it was raining outside", "i read the book before"]
rng = np.random.default_rng(SEED)


def pick(options):
    return options[rng.integers(len(options))]


def misspell(w):
    i = rng.integers(1, len(w) - 1)          # drop, double, swap or replace one letter
    return w[:i] + pick([w[i + 1:], w[i] + w[i:], w[i + 1] + w[i] + w[i + 2:],
                         pick("abcdefghijklmnopqrstuvwxyz") + w[i + 1:]])


def make_review():
    """Two opinions and a filler. A good opinion is 'great' or, one time in five, 'not awful'."""
    good = rng.random() < 0.5
    parts = [pick(FILLERS)]
    for _ in range(2):
        opinion = good if rng.random() < 0.95 else not good
        negated = rng.random() < 0.2
        word = pick(GOOD if opinion != negated else BAD)
        if rng.random() < TYPOS:
            word = misspell(word)
        parts.append(f"the {pick(NOUNS)} was {'not ' if negated else ''}{word}")
    return " ".join(parts[i] for i in rng.permutation(3)), int(good)


def features(text, kind):
    words = text.lower().split()
    if kind == "letters":                    # "_" marks a space, so a group can span two words
        s = "_" + "_".join(words) + "_"
        return sorted({s[i:i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1)})
    pairs = {f"{a} {b}" for a, b in zip(words, words[1:])} if kind == "pairs" else set()
    return sorted(set(words) | pairs)


def string_hash(s, memo={}):
    """FNV-1a with a final mixing step, 32 bits."""
    if s not in memo:
        h = 2166136261
        for byte in s.encode():
            h = (h ^ byte) * 16777619 % 2**32
        h = (h ^ h >> 15) * 2246822519 % 2**32
        memo[s] = h ^ h >> 13
    return memo[s]


class Model:
    """Logistic regression on sparse rows. columns=None keeps a dictionary instead of hashing."""

    def __init__(self, rows, y, columns):
        self.columns, self.vocabulary = columns, {}
        if columns is None:
            for row in rows:
                for f in row:
                    self.vocabulary.setdefault(f, len(self.vocabulary))
        encoded = [self.encode(row) for row in rows]
        self.w, self.b = np.zeros(columns or len(self.vocabulary)), 0.0
        order = np.random.default_rng(5)
        for epoch in range(EPOCHS):
            rate = 2 / (1 + 0.2 * epoch)
            for i in order.permutation(len(rows)):
                at, x = encoded[i]
                error = 1 / (1 + np.exp(-(self.b + self.w[at] @ x))) - y[i]
                self.b -= 0.3 * rate * error
                np.subtract.at(self.w, at, rate * (error * x + 3e-3 * self.w[at]))

    def encode(self, row):
        """Positions and values of the non-zero entries; the row is scaled to length 1."""
        if self.columns is None:
            at, sign = [self.vocabulary[f] for f in row if f in self.vocabulary], 1.0
        else:
            h = np.array([string_hash(f) for f in row])
            at, sign = h % self.columns, np.where(h >> 31, -1.0, 1.0)   # second hash bit = sign
        return np.array(at, int), np.full(len(at), 1 / np.sqrt(len(row))) * sign

    def score(self, row):
        at, x = self.encode(row)
        return self.b + self.w[at] @ x


# --- compute ------------------------------------------------------------
train, test = [[make_review() for _ in range(n)] for n in (TRAIN, TEST)]
y, y_test = [np.array([label for _, label in part]) for part in (train, test)]
sizes = [2**k for k in range(4, 14)] + [None]
kinds = {"words": ("C3", "single words"), "pairs": ("C0", "words + word pairs"), "letters": ("C6", "letter groups (3 to 5)")}
models, accuracy = {}, {}
for kind in kinds:
    rows, rows_test = [[features(text, kind) for text, _ in part] for part in (train, test)]
    models[kind] = [Model(rows, y, size) for size in sizes]
    accuracy[kind] = [np.mean([(m.score(r) > 0) == t for r, t in zip(rows_test, y_test)]) for m in models[kind]]

model = models[FEATURES][-1]
found = [f for f in features(REVIEW, FEATURES) if f in model.vocabulary]
pull = np.array([model.w[model.vocabulary[f]] for f in found]) / np.sqrt(len(features(REVIEW, FEATURES)))
p = 1 / (1 + np.exp(-model.score(features(REVIEW, FEATURES))))

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.5], layout="constrained")
top = np.argsort(-abs(pull))[:15][::-1]
a.barh([found[i] for i in top], pull[top], color=np.where(pull[top] > 0, "C0", "C7"))
a.axvline(0, color="k", lw=0.8)
a.set(title=f"“{REVIEW}”\nP(good) = {p:.0%}", xlabel="speaks for bad  ←   →  speaks for good")
a.grid(axis="y", visible=False)

pos = np.arange(len(sizes))
for kind, (color, label) in kinds.items():
    lw = 3 if kind == FEATURES else 1.6
    b.plot(pos[:-1], accuracy[kind][:-1], color=color, lw=lw, label=label)
    b.plot(pos[-1], accuracy[kind][-1], "o", color=color, ms=4 + lw)
b.set(title="accuracy on new reviews", xlabel="columns used by the hashing trick", xticks=pos,
      xticklabels=[str(s) for s in sizes[:-1]] + ["dictionary"], ylim=(0.45, 1))
b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
b.legend(loc="lower right")

print(f"review: {REVIEW!r}")
print(f"{'features':<26}{'P(good)':>8}{'accuracy':>10}{'columns':>9}")
for kind, (_, label) in kinds.items():
    m = models[kind][-1]
    print(f"{label:<26}{1 / (1 + np.exp(-m.score(features(REVIEW, kind)))):>8.0%}{accuracy[kind][-1]:>10.1%}{len(m.w):>9}")
plt.show()
