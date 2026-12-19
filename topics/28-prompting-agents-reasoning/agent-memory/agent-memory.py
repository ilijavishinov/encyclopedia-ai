"""Memory for agents: which notes should go into the prompt?

Notes about a user are ranked by recency, importance and relevance (the rule of "generative agents").
Eight questions test the ranking. The second plot compares three ways to remember a long history.
"""
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
QUESTION = 0                         # 0 to 7, see EXAM
W_RECENCY = 1.0
W_IMPORTANCE = 1.0
W_RELEVANCE = 1.0
HALF_LIFE = 6                        # days
TODAY = 90
BUDGET = 4000                        # tokens for memory in the prompt
MESSAGES = 1000                      # length of the history
TOP = 3                              # notes that go into the prompt

NOTES = [  # day, importance (1 to 10), text
    (2, 9, "Sam is allergic to peanuts, carries an adrenaline pen"),
    (3, 3, "Sam ate pasta for dinner"),
    (5, 7, "Sam's daughter Lea was born on 14 March 2019"),
    (8, 6, "Sam works as a nurse at the city hospital"),
    (10, 5, "Sam's laptop is an old Dell with a weak battery"), (14, 2, "Sam watched a football match"),
    (17, 6, "The project report is due on 1 June"), (21, 3, "Sam cooked curry for dinner with friends"),
    (25, 2, "It rained, Sam took the bus"), (28, 5, "Lea has swimming lessons on Tuesdays"),
    (33, 3, "Sam tried a new coffee place"), (36, 6, "Sam prefers short answers without bullet points"),
    (40, 4, "Sam bought running shoes, size 42"), (44, 2, "Sam watched a series about cooking"),
    (47, 6, "The project report is now due on 20 June"), (52, 5, "Sam bought a new laptop, a ThinkPad"),
    (55, 3, "Dinner was pizza because the oven broke"), (58, 3, "The oven was repaired"),
    (63, 2, "Sam complained about the late train"), (66, 5, "Lea's swimming lessons moved to Thursdays"),
    (70, 3, "Sam asked for a lentil soup recipe for dinner"),
    (74, 2, "Sam talked about the weather"),
    (78, 6, "Sam has a dentist appointment on 3 July"), (82, 3, "Sam asked how to clean running shoes"),
    (85, 2, "Sam said good morning and talked about coffee"),
    (88, 3, "Sam asked for a dinner idea with rice"),
    (89, 2, "Sam watched a football match on TV")]
EXAM = [  # question, number of the note that is needed, number of its outdated twin
    ("Suggest a recipe for dinner tonight", 0, None), ("Which laptop does Sam use?", 15, 4),
    ("When is the project report due?", 14, 6), ("On which day are Lea's swimming lessons?", 19, 9),
    ("What is Sam's shoe size?", 12, None), ("How old is Lea?", 2, None),
    ("How long should my answers for Sam be?", 11, None), ("What is Sam's job?", 3, None)]
TOPICS = [  # a hand-made stand-in for a neural embedding: words that belong together
    "dinner ate pasta cooked curry pizza oven recipe lentil soup rice cooking coffee cook eat "
    "peanut allergic",
    "allergic adrenaline nurse hospital dentist pen", "works nurse hospital project report due job",
    "daughter lea born old", "laptop dell battery thinkpad",
    "football match swimming swim running shoe shoes lessons", "watched series tv",
    "travel bus train rained weather",
    "style answer answers short long prefers bullet points",
    "june july march tuesdays thursdays day due moved appointment when born old"]
IGNORE = set("sam s is a an the to for with on of and as at was it in my be what which when how does has are "
             "about without because now should by".split())


def words(text):
    found = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in IGNORE]
    return [re.sub("s$", "", w) if len(w) > 3 else w for w in found]


bags = [set(words(text)) for _, _, text in NOTES]
vocabulary = sorted(set().union(*bags, *(words(q) for q, *_ in EXAM)))
rarity = np.array([np.log(1 + len(NOTES) / (1 + sum(w in b for b in bags))) for w in vocabulary])
topic_words = [set(words(t)) for t in TOPICS]


def embed(text):
    """Half of the vector is which words occur, the other half which topics."""
    w = words(text)
    parts = [np.isin(vocabulary, w) * rarity, np.sqrt([sum(x in t for x in w) for t in topic_words])]
    return np.concatenate([p / (np.linalg.norm(p) or 1) for p in parts]) / np.sqrt(2)


def stretch(x):
    """Lowest value becomes 0, highest 1."""
    return (x - x.min()) / (np.ptp(x) or 1)


written = [i for i, n in enumerate(NOTES) if n[0] <= TODAY]
days = np.array([NOTES[i][0] for i in written])
importance = np.array([NOTES[i][1] for i in written], float)
vectors = np.array([embed(NOTES[i][2]) for i in written])


def rank(question):
    """The three parts of the score of every note, and the order, best note first."""
    parts = np.array([W_RECENCY * stretch(0.5 ** ((TODAY - days) / HALF_LIFE)),
                      W_IMPORTANCE * stretch(importance),
                      W_RELEVANCE * stretch(vectors @ embed(question))])
    return parts, np.lexsort((-days, -parts.sum(0).round(9)))     # ties: newer note first


def grade(question, needed, outdated):
    order = [written[i] for i in rank(question)[1]]
    if needed not in order[:TOP]:
        return "missed"
    if outdated in order and order.index(outdated) < order.index(needed):
        return "outdated note first"
    return "ok"


def remembered(age):
    """Chance that a fact from `age` messages ago is in the prompt: window, running summary, search."""
    per_message, per_fact, stands_out = 60, 20, 3
    recent = BUDGET / 2 / per_message             # half of the budget: last messages, word for word
    capacity = BUDGET / 2 / per_fact              # the other half: facts in the summary ...
    k = min(recent, MESSAGES)                     # ... or whole messages found by search
    rewrites, total = np.floor(age / recent + 1e-9), np.floor(MESSAGES / recent + 1e-9)
    full = np.ceil(capacity / recent)         # the first rewrites lose nothing: the summary is not full yet
    lossy = np.maximum(0, total - np.maximum(full, total - rewrites))
    found = norm.cdf(stands_out - norm.ppf(1 - k / MESSAGES))
    return (age < 2 * recent, np.where(age < recent, 1, (capacity / (capacity + recent)) ** lossy),
            np.where(age < recent, 1, found))


# --- compute ------------------------------------------------------------
question, needed, outdated = EXAM[QUESTION]
parts, order = rank(question)
grades = [grade(*e) for e in EXAM]
age = np.geomspace(1, MESSAGES, 2000)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7.5), layout="constrained")
top, bottom = (part.subplots() for part in fig.subfigures(2, 1, height_ratios=[1.3, 1]))
best = order[:8]
left = np.zeros(len(best))
for part, name, color in zip(parts, ["recency", "importance", "relevance"], ["C3", "C6", "C0"]):
    top.barh(range(len(best)), part[best], left=left, color=color, label=name)
    left += part[best]
top.axhline(min(TOP, len(best)) - 0.5, color="k", lw=1, ls="--", label=f"top {TOP} go into the prompt")
top.set_yticks(range(len(best)), [f"{NOTES[written[i]][2]}  (day {NOTES[written[i]][0]})" for i in best])
for i, label in zip(best, top.get_yticklabels()):
    label.set_color("C5" if written[i] == needed else "C7" if written[i] == outdated else "k")
top.invert_yaxis()
top.set_title(f'"{question}"  (green: needed, red: outdated)', loc="right")
top.set_xlabel("score")
top.legend(loc="lower right")
for y, name, color in zip(remembered(age), ["last messages only", "last messages + running summary",
                                            "last messages + search"], ["C1", "C6", "C0"]):
    bottom.semilogx(age, y, color=color, label=name)
bottom.set(xlabel="age of the fact (messages ago)", ylabel="fact is in the prompt", ylim=(0, 1.05))
bottom.legend()

for (q, *_), g in zip(EXAM, grades):
    print(f"{q:<42} {g}")
print(f"passed: {grades.count('ok')} of 8")
for a in (10, 110, 320):
    print(f"fact from {a:>3} messages ago:  window {remembered(a)[0]:.0%}, summary {remembered(a)[1]:.0%},",
          f"search {remembered(a)[2]:.0%}")
plt.show()
