"""Sentiment analysis: a word list with rules against a learned classifier.

Judges a sentence both ways, then measures both on simulated reviews from two domains
to show what labelled examples buy, and what happens when they come from elsewhere.
"""
from collections import Counter
from math import log

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SENTENCE = "the acting was great but the ending was not good"
DOMAIN = "films"        # films or kitchen machines
TRAIN_REVIEWS = 500
RULES = True            # word list: handle not / very / but
SEED = 4

WORD_LIST = dict(good=1.9, great=3.1, excellent=2.7, perfect=2.7, nice=1.8, fine=0.8, lovely=2.8, bad=-2.5, awful=-2.0,
                 terrible=-2.1, poor=-2.1, disappointing=-2.2, boring=-1.3, horrible=-2.5, scary=-2.2, dark=-1.0,
                 broken=-2.1, love=3.2, hate=-2.7, happy=2.7, weak=-1.9)
BOOSTERS = dict(very=0.293, really=0.293, extremely=0.293, so=0.293, slightly=-0.293, somewhat=-0.293)
NEGATIONS = {"not", "never", "no", "hardly", "isn't", "wasn't", "don't", "nothing"}

# the simulated reviews: 55% general opinion words, 45% words typical of the domain
GENERAL = ("good great excellent perfect nice fine lovely".split(),
           "bad awful terrible poor disappointing boring horrible".split())
DOMAINS = {     # things to judge, positive words, negative words, neutral filler sentences
    "films": ("plot acting ending music dialogue story".split(),
              "gripping unpredictable moving scary dark fresh".split(), "predictable slow flat light long cold".split(),
              ["we saw it on friday", "it runs for two hours", "the cinema was full", "i read the book before"]),
    "kitchen machines": ("motor lid handle blender kettle blade".split(),
                         "quiet light sharp sturdy fast predictable".split(),
                         "unpredictable loud flimsy slow hot leaking".split(),
                         ["it arrived on friday", "we use it for soup", "it has two speeds", "i bought it for my sister"])}


def make_reviews(domain, n, rng):
    things, *opinions, fillers = DOMAINS[domain]
    def pick(options): return options[rng.integers(len(options))]

    def clause(good):
        negated = rng.random() < 0.15
        side = 0 if good != negated else 1
        word = pick((GENERAL if rng.random() < 0.55 else opinions)[side])
        booster = pick(["very ", "really ", "slightly "]) if rng.random() < 0.2 else ""
        return f"the {pick(things)} was {'not ' if negated else ''}{booster}{word}"

    reviews = []
    for _ in range(n):
        good, mixed, parts = rng.random() < 0.5, rng.random() < 0.35, 2 + rng.integers(2)
        # in a mixed review the clauses before "but" say the opposite
        clauses = [clause(good != (mixed and i < parts - 1)) for i in range(parts)]
        text = " and ".join(clauses[:-1]) + (" but " if mixed else " and ") + clauses[-1]
        if rng.random() < 0.6:
            text = " and ".join([text, pick(fillers)][::1 if rng.random() < 0.5 else -1])
        reviews.append((text.split(), good != (rng.random() < 0.04)))       # 4% wrong labels
    return reviews


def list_scores(words, rules):
    """VADER's idea: look up each word, then repair the value with a few rules."""
    scores = np.array([WORD_LIST.get(w, 0.0) for w in words])
    if not rules:
        return scores
    for i in np.flatnonzero(scores):
        before = words[max(0, i - 3):i][::-1]                               # nearest word first
        for w, fade in zip(before, (1, 0.95, 0.9)):
            scores[i] += np.sign(scores[i]) * BOOSTERS.get(w, 0) * fade
        if NEGATIONS & set(before):
            scores[i] *= -0.74
    if "but" in words:
        but = len(words) - 1 - words[::-1].index("but")
        scores *= np.where(np.arange(len(words)) < but, 0.5, 1.5)
    return scores


def features(words): return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class NaiveBayes:
    def __init__(self, reviews):
        self.count = {True: Counter(), False: Counter()}                    # feature -> number of reviews with it
        for words, good in reviews:
            self.count[good].update(set(features(words)))
        self.known = set(self.count[True]) | set(self.count[False])
        self.total = {y: sum(c.values()) + 0.5 * len(self.known) for y, c in self.count.items()}
        good = sum(y for _, y in reviews)
        self.prior = log((good + 1) / (len(reviews) - good + 1))

    def weight(self, f):
        if f not in self.known:
            return 0.0
        return log((self.count[True][f] + 0.5) / self.total[True]) - log((self.count[False][f] + 0.5) / self.total[False])

    def score(self, words): return self.prior + sum(self.weight(f) for f in set(features(words)))


def accuracy(score, reviews):
    s = np.array([score(words) for words, _ in reviews])
    return np.mean(np.where(s == 0, 0.5, (s > 0) == [y for _, y in reviews]))     # no opinion = coin flip


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
other = next(d for d in DOMAINS if d != DOMAIN)
test = make_reviews(DOMAIN, 600, rng)
sizes = [10, 20, 50, 100, 200, 500, 1000, 2000]
curves = {d: np.zeros(len(sizes)) for d in (DOMAIN, other)}
for domain in curves:
    for _ in range(3):                                                      # average over 3 training sets
        pool = make_reviews(domain, max(sizes), rng)
        curves[domain] += [accuracy(NaiveBayes(pool[:n]).score, test) / 3 for n in sizes]
by_list = {rules: accuracy(lambda words: list_scores(words, rules).sum(), test) for rules in (False, True)}
model = NaiveBayes(make_reviews(DOMAIN, TRAIN_REVIEWS, rng))
words = SENTENCE.lower().replace(",", "").split()
from_list = list_scores(words, RULES)

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.5, 8.5), height_ratios=[1, 1, 1.4], layout="constrained")
x = np.arange(len(words))
pairs = [f"{p} {q}" for p, q in zip(words, words[1:])]
single, double = np.array([model.weight(w) for w in words]), np.array([model.weight(p) for p in pairs])
for ax, at, values, width, alpha in [(a, x, from_list, 0.6, 1), (b, x, single, 0.4, 1), (b, x[1:] - 0.5, double, 0.4, 0.5)]:
    ax.bar(at, values, width, color=np.where(values > 0, "C0", "C7"), alpha=alpha)
a.set_title(f"word list{' + rules' if RULES else ''}: sum {from_list.sum():+.2f}")
b.set_title(f"learned from {TRAIN_REVIEWS} reviews of {DOMAIN}: sum {model.score(words):+.2f} (pale = pair of words)")
for ax in (a, b):
    ax.axhline(0, color="0.5", lw=1)
    ax.set_xticks(x, words)
c.plot(sizes, curves[DOMAIN], "C2", lw=2.5, label=f"trained on {DOMAIN}")
c.plot(sizes, curves[other], "C6", lw=2.5, label=f"trained on {other}")
c.axhline(by_list[True], color="C3", lw=2.5, label="list + rules")
c.axhline(by_list[False], color="C3", lw=2, ls="--", label="list only")
c.set(xscale="log", xlabel="labelled reviews", ylabel="accuracy", title=f"accuracy on 600 new reviews of {DOMAIN}")
c.legend(loc="lower right")

print(f"{'sentence, word list':<28}{from_list.sum():+.2f}")
print(f"{'sentence, learned':<28}{model.score(words):+.2f}")
print(f"{'accuracy, list only':<28}{by_list[False]:.1%}")
print(f"{'accuracy, list + rules':<28}{by_list[True]:.1%}")
for d, curve in curves.items():
    print(f"trained on {d:<17}{curve[5]:.1%} with 500 reviews, {curve[-1]:.1%} with 2000")
plt.show()
