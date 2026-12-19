"""Multi-hop & iterative retrieval: use each answer to write the next search.

Generates a small world of invented facts, asks questions that need chains of 1 to 4 facts,
and compares one search with two loops that search again after every intermediate answer.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRATEGY = "self-ask"  # one search, self-ask, question + last   (used for the printed example)
HOPS = 3               # hops of the printed example, 1 to 4
K = 3                  # passages read per search
READING_ERROR = 0.0
DISTRACTORS = 2        # distracting sentences per name, on average
SYNONYMS = False       # does the search engine know that "designed" and "engineer" belong together?
SEED = 18

BIRDS = """Kestrel Heron Otter Falcon Marten Badger Lynx Raven Osprey Beaver Plover Swallow Magpie Curlew
Ermine Bittern Sparrow Wren Dipper Siskin Merlin Petrel Linnet Grebe""".split()
TOWNS = "Pellmar Tarn Saro Dunwick Vesper Aldhaven Brunn Corvale Estmere Fenwold Garrow Hethel".split()
PROVINCES = "Orvan Lissa Merrow Skane Tolvar".split()
# the four links of the chain: ways to state the fact, ways to ask for it ({a} is known, {b} is wanted)
FACTS = [["The {a} was designed by {b}.", "The {a} is the work of the engineer {b}.",
          "{b} drew the plans of the {a}."],
         ["{a} was born in {b}.", "{a} comes from the town of {b}.", "The birthplace of {a} is {b}."],
         ["{a} lies in the province of {b}.", "The town of {a} belongs to {b}.",
          "The province of {b} includes the town of {a}."],
         ["The province of {a} is led by {b}.", "{b} is the governor of {a}.",
          "{b} leads the province of {a}."]]
ASK = [["Who designed the {a}?", "Who is the engineer of the {a}?", "Who drew the plans of the {a}?"],
       ["In which town was {a} born?", "From which town comes {a}?", "What is the birthplace of {a}?"],
       ["In which province lies {a}?", "To which province belongs the town of {a}?",
        "Which province includes the town of {a}?"],
       ["Who leads the province of {a}?", "Who is the governor of {a}?",
        "By whom is the province of {a} led?"]]
FULL = [None, "In which town was the designer of the {a} born?",
        "In which province was the designer of the {a} born?",
        "Who leads the province in which the designer of the {a} was born?"]
NOISE = [["The {a} opened in {n}.", "The {a} is {n} metres long.",
          "The {a} was repaired after the flood of {n}."],
         ["{a} won a medal in {t}.", "{a} taught at the school of {t} for many years.",
          "{a} wrote a letter from {t}."],
         ["The market of {a} opens at dawn.", "{a} is famous for its wool.",
          "Trains to {a} leave twice a day."],
         ["{a} exports apricots and wool.", "The flag of {a} shows a heron.", "Winters in {a} are long."]]
GROUPS = ["designed designer work engineer drew plans", "born birthplace comes",
          "lies belongs includes province", "led leads governor"]
MEANING = {"designer": "designed"}
if SYNONYMS:
    MEANING = {w: f"={i}" for i, group in enumerate(GROUPS) for w in group.split()}
STOP_WORDS = set("the a an of in is was by to from and for at its it which who what where".split())
rng = np.random.default_rng(SEED)

# --- the world: facts and distracting sentences ----------------------------
names = [f"{f} {n}" for f in "Ada Olaf Ines Tomas Marta Erik Lena Pavel".split()
         for n in "Voss Brandt Moreno Reil Hollis Okafor".split()]
names = [names[i] for i in rng.permutation(len(names))]
bridges, people, governors = [b + " Bridge" for b in BIRDS], names[:24], names[24:29]
follows = [dict(zip(bridges, people)), {p: rng.choice(TOWNS) for p in people},
           {t: PROVINCES[i % 5] for i, t in enumerate(TOWNS)}, dict(zip(PROVINCES, governors))]
docs = []                               # (sentence, link number or -1, known name, wanted name)
for link, pairs in enumerate(follows):
    for a, b in pairs.items():
        docs.append((rng.choice(FACTS[link]).format(a=a, b=b), link, a, b))
        for _ in range(rng.integers(2 * DISTRACTORS + 1)):
            text = rng.choice(NOISE[link]).format(a=a, t=rng.choice(TOWNS), n=rng.integers(1850, 1990))
            docs.append((text, -1, a, None))


# --- BM25 keyword search -------------------------------------------------
def tokens(text):
    return [MEANING.get(w, w) for w in re.findall("[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


counts = [Counter(tokens(d[0])) for d in docs]
lengths = np.array([sum(c.values()) for c in counts])
vocabulary = {w: i for i, w in enumerate(sorted(set().union(*counts)))}
tf = np.zeros((len(docs), len(vocabulary)))
for i, c in enumerate(counts):
    for w, n in c.items():
        tf[i, vocabulary[w]] = n
df = (tf > 0).sum(0)
idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
bm25 = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths / lengths.mean())[:, None])


def search(query, k):
    score = bm25[:, [vocabulary[w] for w in set(tokens(query)) if w in vocabulary]].sum(1)
    return [i for i in np.argsort(-score, kind="stable")[:k] if score[i] > 0]


# --- the question answering loop -------------------------------------------
def read(link, a, hits):
    """The "LLM": prefers the right sentence, otherwise believes the best-ranked one of the same kind."""
    facts = [docs[i] for i in hits if docs[i][1] == link]
    right = [f[3] for f in facts if f[2] == a]
    wrong = [f[3] for f in facts if f[2] != a]
    if right and rng.random() >= READING_ERROR:
        return right[0]
    return wrong[0] if wrong else None


def answer(question_id, hops, strategy):
    a = bridges[question_id]
    question = FULL[hops - 1].format(a=a) if hops > 1 else ASK[0][question_id % 3].format(a=a)
    truth, steps, query = a, [], question
    for link in range(hops):
        truth = follows[link][truth]
        if strategy == "self-ask":                     # a fresh question about the name just learned
            query = ASK[link][(question_id + link) % 3].format(a=a)
        if strategy != "one search" or link == 0:      # one search reads the same number of passages at once
            hits = search(query, K * hops if strategy == "one search" else K)
            steps.append((query, hits))
        found = read(link, a, hits)
        if found is None:
            return False, steps, None
        query = question + " " + FACTS[link][0].format(a=a, b=found)
        a = found
    return a == truth, steps, a


# --- compute ------------------------------------------------------------
COLORS = {"one search": "C3", "self-ask": "C0", "question + last": "C2"}
repeats = 20 if READING_ERROR else 1
right = {s: [np.mean([answer(i, h, s)[0] for i in range(24) for _ in range(repeats)]) for h in (1, 2, 3, 4)]
         for s in COLORS}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
hops = np.arange(1, 5)
for s, color in COLORS.items():
    ax.plot(hops, right[s], "o-", color=color, lw=3 if s == STRATEGY else 1.6, label=s)
ax.plot(hops, right["self-ask"][0] ** hops, "--", color="0.6", label="(self-ask at one hop) ^ hops")
ax.set(xticks=hops, xlabel="hops needed", ylabel="questions answered", ylim=(-0.02, 1.04),
       title=f"{len(docs)} sentences, {K} passages per search, reading error {READING_ERROR:.0%}")
ax.legend()

example = next((i for i in range(24) if answer(i, HOPS, STRATEGY)[0]), 0)      # a question that works, if any
ok, steps, final = answer(example, HOPS, STRATEGY)
for n, (query, hits) in enumerate(steps, 1):
    print(f"search {n}: {query}")
    for i in hits[:4]:
        print("    ", docs[i][0])
print(f"answer: {final} ({'right' if ok else 'wrong'})\n")
print("questions answered   " + "".join(f"{h} hop{'s' if h > 1 else '':<5}" for h in hops))
for s, row in right.items():
    print(f"  {s:<19}" + "".join(f"{v:<9.0%}" for v in row))
plt.show()
