"""HippoRAG: personalized PageRank as associative memory.

Builds a small phrase graph from sixteen invented passages, spreads activation
from the entities in a question, and ranks the passages by the activation they collect.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "a"      # a, b, c, d (see QUESTIONS)
RESTART = 0.5       # probability of jumping back to a seed at every step
STEPS = 30          # random-walk steps
SYNONYMS = True     # link "Tamsin Reed" and "T. Reed"
SPECIFICITY = True  # rare seeds start with more activation

# each passage comes with the triples an LLM would extract from it
PASSAGES = [
    ("Tamsin Reed is a professor of biology at Pellmar University.", [("Tamsin Reed", "Pellmar University")]),
    ("Oren Vale is a professor of physics at Pellmar University.", [("Oren Vale", "Pellmar University")]),
    ("Mira Holt is a professor of engineering at Pellmar University.", [("Mira Holt", "Pellmar University")]),
    ("Jonas Pike is a professor of history at Pellmar University.", [("Jonas Pike", "Pellmar University")]),
    ("Tamsin Reed explained how the glimmerfish makes its blue light.", [("Tamsin Reed", "glimmerfish")]),
    ("Lena Sorrel studies the diet of the glimmerfish.", [("Lena Sorrel", "glimmerfish")]),
    ("Dara Quill films the glimmerfish at night.", [("Dara Quill", "glimmerfish")]),
    ("The glimmerfish lives only in Lake Orvan.", [("glimmerfish", "Lake Orvan")]),
    ("Every winter Lake Orvan freezes and the ice carries wagons.", [("Lake Orvan", "winter ice")]),
    ("Lena Sorrel works at the Saro Institute.", [("Lena Sorrel", "Saro Institute")]),
    ("The Saro Institute was founded by Ada Brenn.", [("Saro Institute", "Ada Brenn")]),
    ("T. Reed received the Vela Prize for work on living light.", [("T. Reed", "Vela Prize")]),
    ("The Vela Prize is awarded every second year by the Orvan Academy.", [("Vela Prize", "Orvan Academy")]),
    ("Oren Vale predicts the tides.", [("Oren Vale", "tides")]),
    ("Mira Holt designs wind turbines.", [("Mira Holt", "wind turbines")]),
    ("Jonas Pike wrote a book about the Kestrel Bridge.", [("Jonas Pike", "Kestrel Bridge")]),
]
QUESTIONS = {       # text, seed entities, passages needed for the answer
    "a": ("Which Pellmar University professor studies the glimmerfish?", ["Pellmar University", "glimmerfish"], [0, 4]),
    "b": ("Which prize did Tamsin Reed receive?", ["Tamsin Reed"], [11]),
    "c": ("Who founded the institute where Lena Sorrel works?", ["Lena Sorrel"], [9, 10]),
    "d": ("What happens to Lake Orvan in winter?", ["Lake Orvan"], [8]),
}
PLACE = {           # where to draw each phrase
    "Pellmar University": (3, 3.15), "glimmerfish": (7, 3.15), "Tamsin Reed": (5, 4.2), "Oren Vale": (2.1, 4.8),
    "tides": (0.7, 5.6), "Mira Holt": (1, 3.5), "wind turbines": (0.8, 2.1), "Jonas Pike": (2.5, 1.5),
    "Kestrel Bridge": (1.1, 0.7), "Lena Sorrel": (8.5, 3.9), "Saro Institute": (9.3, 2.7), "Ada Brenn": (9.3, 1.2),
    "Dara Quill": (7, 5.2), "Lake Orvan": (7.4, 1.7), "winter ice": (7.9, 0.6), "T. Reed": (5, 2.2),
    "Vela Prize": (4.2, 0.8), "Orvan Academy": (5.9, 0.7)}

# --- index: which phrases occur where, and which are linked --------------
names = list(PLACE)
index = {n: i for i, n in enumerate(names)}
links = np.zeros((len(names), len(names)))
occurs = np.zeros((len(names), len(PASSAGES)))      # phrase i occurs in passage d
for d, (_, triples) in enumerate(PASSAGES):
    for a, b in triples:
        links[index[a], index[b]] += 1
        links[index[b], index[a]] += 1
        occurs[[index[a], index[b]], d] = 1
if SYNONYMS:
    a, b = index["Tamsin Reed"], index["T. Reed"]
    links[a, b] = links[b, a] = 1
walk = links / links.sum(1, keepdims=True)          # row i: where a walker at i goes next


def personalized_pagerank(seeds, restart, steps):
    start = np.zeros(len(names))
    for s in seeds:
        start[index[s]] = 1 / occurs[index[s]].sum() if SPECIFICITY else 1
    start /= start.sum()
    p = start.copy()
    for _ in range(steps):
        p = restart * start + (1 - restart) * walk.T @ p
    return p


question, seeds, needed = QUESTIONS[QUESTION]
activation = personalized_pagerank(seeds, RESTART, STEPS)
score = activation @ occurs                         # a passage collects the activation of its phrases
order = np.argsort(-score, kind="stable")
ranks = {d: int(np.where(order == d)[0][0]) + 1 for d in needed}

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(2, 1, figsize=(9, 8.5), height_ratios=[1.15, 1], layout="constrained")
for d, (_, triples) in enumerate(PASSAGES):
    for a, b in triples:
        color, width = ("C1", 2.5) if d in needed else ("0.75", 1)
        left.plot(*zip(PLACE[a], PLACE[b]), color=color, lw=width, zorder=1)
if SYNONYMS:
    left.plot(*zip(PLACE["Tamsin Reed"], PLACE["T. Reed"]), color="C2", ls="--", lw=2, zorder=1)
xy = np.array([PLACE[n] for n in names])
is_seed = np.array([n in seeds for n in names])
left.scatter(*xy.T, s=40 + 900 * activation / activation.max(), c=np.sqrt(activation), cmap="Blues", vmin=-0.1,
             edgecolor=np.where(is_seed, "C3", "0.6"), lw=np.where(is_seed, 3, 0.8), zorder=2)
for n, (x, y), p in zip(names, xy, activation):
    left.annotate(n, (x, y), xytext=(0, -5 - 15 * np.sqrt(p / activation.max())), textcoords="offset points",
                  ha="center", va="top", fontsize=9)
left.set(title=f"{question}\n(node size = activation, thick ring = seed, orange = needed passage)",
         xticks=[], yticks=[], ylim=(-0.1, 6))
left.grid(False)

y = np.arange(len(PASSAGES))
right.barh(y, score[order], color=["C1" if d in needed else "C0" for d in order])
for i, d in enumerate(order):
    right.text(score[order[0]] * 0.01 + score[d], i, PASSAGES[d][0], va="center", fontsize=8)
right.set(title="passages by collected activation", yticks=y, yticklabels=y + 1, xlim=(0, score.max() * 1.9), ylabel="rank")
right.invert_yaxis()

print("question       ", question)
print("seeds          ", ", ".join(seeds))
for d in needed:
    print(f"needed passage  rank {ranks[d]:>2} of {len(PASSAGES)}, score {score[d]:.3f}: {PASSAGES[d][0]}")
best = max((n for n in names if n not in seeds), key=lambda n: activation[index[n]])
print(f"most activated phrase besides the seeds: {best} ({activation[index[best]]:.1%})")
plt.show()
