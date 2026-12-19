"""Part-of-speech tagging & named entity recognition.

Learns a tagger by counting (a hidden Markov model) from an invented labelled corpus,
tags one sentence with Viterbi, and compares it with tagging every word on its own.
"""
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TASK = "pos"              # pos (parts of speech) or ner (names)
SENTENCE = ""             # empty = the page's first example for the task
TRAIN_SENTENCES = 320
NEIGHBOUR_WEIGHT = 1.0    # 0 = each word alone, 1 = hidden Markov model
SEED = 11

# --- two invented corpora: a sentence is a list of (word, tag) -----------
LEXICON = {
    "NOUN": """can fish light watch saw book plant guard duck time run dog garden answer drink boat cook friend letter
        station teacher bakery question reader kitchen builder painter farmer collection decision painting building morning
        window hunter dancer invention direction writer kindness darkness speaker mountain singer promotion sadness driver
        station lesson""",
    "VERB": """saw can like fish light watch book plant guard duck run answer drink cook finds buys visits follows opens
        closes paints builds carries cleans draws hears sells washes repairs remembers modernizes organizes examines""",
    "ADJ": """old light small fast red cold quiet fresh clean beautiful careful famous dangerous peaceful curious useful
        wooden golden nervous""",
    "ADV": "fast often slowly quickly quietly early carefully suddenly happily",
    "PRON": "they we you she he I", "AUX": "can will must should", "ADP": "like with in near on from behind"}
FIRST = "Anna James Maria Jordan Victoria Austin Paris Charlotte Florence Peter Laura Karim Olga".split()
LAST = "Lee Washington Ford Hill Berlin Moore Novak Bauer Costa Silva Weber".split()
PLACES = ("London,Washington,Paris,Berlin,Jordan,Victoria,Austin,Florence,New York,Cape Town,Buenos Aires,Madrid,Oslo,"
          "Vienna").split(",")
FIRMS = ("Ford,Washington Post,Bank of London,Apple,Hill Group,Shell,Moore Brothers,Berlin Airlines,United Nations,"
         "Siemens").split(",")
TEMPLATES = """P flew to L on D;P works for G in L;G opened an office in L;G hired P last week;the mayor of L met P
shares of G fell on D;P left G in D;it rained in L on D;the train from L to L was late;P and P visited L
a spokesman for G said P would resign;they moved from L to L;G sued G on D;doctors in L treated P;P moved to L in D
the owner of G thanked P""".replace("\n", ";").split(";")
EXAMPLES = {"pos": "they can fish near the old can", "ner": "Washington flew to Washington in March"}
TAGS = {"pos": "DET ADJ NOUN PRON AUX VERB ADV ADP", "ner": "O B-PER I-PER B-LOC I-LOC B-ORG I-ORG"}[TASK].split()
rng = np.random.default_rng(SEED)
def choice(options): return options[rng.integers(len(options))]


def frequent_first(options, steepness):
    """Words early in the list are drawn much more often, as in real text."""
    while (i := int(rng.exponential() * len(options) / steepness)) >= len(options):
        pass
    return options[i]


def pick(tag): return frequent_first(LEXICON[tag].split(), 3.5), tag


def noun_phrase(is_object):
    if rng.random() < (0.2 if is_object else 0.4):
        return [(choice("her him it them".split()), "PRON")] if is_object else [pick("PRON")]
    phrase = [] if is_object and rng.random() < 0.25 else [(choice("the the the a a this her every my".split()), "DET")]
    phrase += [pick("ADJ")] * (rng.random() < 0.35) + [pick("NOUN")]
    return phrase + ([pick("ADP")] + noun_phrase(True) if rng.random() < 0.12 else [])


def pos_sentence():
    s = noun_phrase(False) + [pick("AUX")] * (rng.random() < 0.4) + [pick("VERB")]
    u = rng.random()
    s += noun_phrase(True) if u < 0.72 else []
    s += [pick("ADP")] + noun_phrase(True) if u > 0.55 else []
    return s + [pick("ADV")] * (rng.random() < 0.2)


def rare(endings):
    syllables = "ka mo rin del vas tor bel nim sal gor len dra".split()
    return (choice(syllables) + choice(syllables) + choice(endings.split())).capitalize()


def fill(slot):
    if slot not in "PLGD":
        return [(slot, "O")]
    if slot == "D":
        return [(choice("Monday Friday Sunday March June".split()), "O")]
    made_up = rng.random() < 0.25
    if slot == "P":
        first = rare("a o in") if made_up else frequent_first(FIRST, 3)
        last = rare("son er ini") if rng.random() < 0.25 else frequent_first(LAST, 3)
        u = rng.random()
        name, kind = [first, last] if u < 0.55 else [last] if u < 0.8 else [first], "PER"
    elif slot == "L":
        name, kind = [rare("burg ton ville")] if made_up else frequent_first(PLACES, 3).split(), "LOC"
    else:
        name, kind = [rare("tech corp")] if made_up else frequent_first(FIRMS, 3).split(), "ORG"
    return [(w, ("I-" if i else "B-") + kind) for i, w in enumerate(name)]


def ner_sentence(): return [pair for slot in choice(TEMPLATES).split() for pair in fill(slot)]


# --- the tagger ----------------------------------------------------------
def form(w): return ("X" if w[0].isupper() else "x") + w[-2:].lower()     # capital letter + last two letters


class Tagger:
    """Learning is counting: tag -> word and tag -> next tag."""

    def __init__(self, sentences):
        T = len(TAGS)
        self.words, forms = defaultdict(lambda: np.zeros(T)), defaultdict(lambda: np.zeros(T))
        follow, self.count = np.zeros((T + 1, T)), np.zeros(T)            # last row of follow = start of sentence
        for s in sentences:
            before = T
            for w, t in s:
                t = TAGS.index(t)
                self.words[w][t] += 1
                self.count[t] += 1
                follow[before, t] += 1
                before = t
        for w, c in self.words.items():                                   # rare words stand in for unknown ones
            if c.sum() <= 3:
                forms[form(w)][c.argmax()] += 1
        self.forms, self.rare = forms, sum(forms.values(), np.zeros(T))
        self.case = {x: sum((c for f, c in forms.items() if f[0] == x), np.zeros(T)) for x in "Xx"}
        self.follow = np.log((follow + 0.1) / (follow + 0.1).sum(1, keepdims=True))
        self.prior = np.log((self.count + 0.1) / (self.count + 0.1).sum())

    def word_given_tag(self, w):
        case, f = self.case[form(w)[0]], self.forms.get(form(w), 0)
        unknown = (self.rare + 0.1) / (self.count + 1) * (case + 0.05) / (self.rare + 0.1) * (f + 0.2) / (case + 5)
        if w not in self.words:
            return np.log(unknown)
        return np.log(0.98 * self.words[w] / np.maximum(self.count, 1) + 0.02 * unknown)

    def scores(self, sentence, weight):
        step = weight * self.follow + (1 - weight) * self.prior
        return np.array([self.word_given_tag(w) for w in sentence]), step[:-1], step[-1]

    def viterbi(self, sentence, weight):
        E, step, start = self.scores(sentence, weight)
        best, back = start + E[0], []
        for e in E[1:]:
            options = best[:, None] + step                                # rows: previous tag, columns: next tag
            back.append(options.argmax(0))
            best = options.max(0) + e
        path = [best.argmax()]
        for b in reversed(back):
            path.append(b[path[-1]])
        return path[::-1]

    def probabilities(self, sentence, weight):
        """Forward-backward: how sure is each tag, summed over all paths?"""
        E, step, start = self.scores(sentence, weight)
        F, Z = [start + E[0]], [np.zeros(len(TAGS))]
        for e in E[1:]:
            F.append(np.logaddexp.reduce(F[-1][:, None] + step, axis=0) + e)
        for e in E[:0:-1]:
            Z.insert(0, np.logaddexp.reduce(step + e + Z[0], axis=1))
        P = np.array(F) + Z
        return np.exp(P - np.logaddexp.reduce(P, axis=1, keepdims=True))


def entities(tags):
    spans = []
    for i, t in enumerate(tags):
        if t[0] == "I" and spans and spans[-1][1] == i - 1 and spans[-1][2] == t[2:]:
            spans[-1][1] = i
        elif t != "O":
            spans.append([i, i, t[2:]])
    return {tuple(s) for s in spans}


def evaluate(tagger, weight):
    """Accuracy per word, and the harder measure: ambiguous words only (pos) or F1 of whole names (ner)."""
    right, hard, sizes = [], [], np.zeros(3)
    for s in test:
        gold = [t for _, t in s]
        guess = [TAGS[k] for k in tagger.viterbi([w for w, _ in s], weight)]
        right += [g == t for g, t in zip(guess, gold)]
        hard += [g == t for g, (w, t) in zip(guess, s) if w in ambiguous]
        a, b = entities(gold), entities(guess)
        sizes += len(a & b), len(a), len(b)
    return np.mean(right), np.mean(hard) if TASK == "pos" else 2 * sizes[0] / (sizes[1] + sizes[2])


# --- compute ------------------------------------------------------------
make = pos_sentence if TASK == "pos" else ner_sentence
train, test = [make() for _ in range(1280)], [make() for _ in range(300)]
tags_of = Counter(w for w, _ in {pair for s in train + test for pair in s})
ambiguous = {w for w, n in tags_of.items() if n > 1}
sizes = [5, 10, 20, 40, 80, 160, 320, 640, 1280]
curves = np.array([[evaluate(Tagger(train[:n]), w) for w in (0, 1)] for n in sizes])
tagger = Tagger(train[:TRAIN_SENTENCES])
sentence = (SENTENCE or EXAMPLES[TASK]).split()
path, alone = tagger.viterbi(sentence, NEIGHBOUR_WEIGHT), tagger.viterbi(sentence, 0)
P = tagger.probabilities(sentence, NEIGHBOUR_WEIGHT)

# --- draw ---------------------------------------------------------------
fig, (top, low) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[1.2, 1], layout="constrained")
xs, ys = np.meshgrid(range(len(sentence)), range(len(TAGS)), indexing="ij")
top.plot(alone, "--", color="C1", lw=2, label="each word's usual tag")
top.plot(path, color="C0", lw=3, label="best path with neighbours")
top.scatter(xs, ys, s=12 + 350 * P, color="C0", zorder=3)
top.set_xticks(range(len(sentence)), sentence, fontsize=11, weight="bold")
top.set_yticks(range(len(TAGS)), TAGS)
top.xaxis.tick_top()
top.invert_yaxis()
top.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2)
hard_name = "ambiguous words" if TASK == "pos" else "F1 of whole names"
for j, (color, name) in enumerate([("C1", "each word alone"), ("C0", "with neighbours")]):
    low.plot(sizes, curves[:, j, 0], color=color, lw=2, label=f"{name}: all words")
    low.plot(sizes, curves[:, j, 1], "--", color=color, lw=2, label=f"{name}: {hard_name}")
low.set(xscale="log", xlabel="labelled training sentences", ylabel="accuracy / F1", ylim=(None, 1.01))
low.set_xticks(sizes, sizes)
low.minorticks_off()
low.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2)

print(" ".join(f"{w}/{TAGS[k]}" for w, k in zip(sentence, path)))
for name, weight in [("each word alone", 0), ("with neighbours", NEIGHBOUR_WEIGHT)]:
    accuracy, hard = evaluate(tagger, weight)
    print(f"{name}: {accuracy:.1%} of all words, {hard:.1%} {hard_name}")
plt.show()
