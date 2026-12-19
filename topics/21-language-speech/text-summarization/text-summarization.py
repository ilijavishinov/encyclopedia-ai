"""Text summarization: extractive & abstractive.

Scores the sentences of a short article in three ways, picks a summary while avoiding
repetition, and compares every method with a summary written by a human.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ARTICLE = "news report"     # news report, story with a late point, three merged reports
METHOD = "network"          # first, words, network, best
SENTENCES = 3               # length of the summary
PENALTY = 0.5               # penalty for repeating what is already in the summary

ARTICLES = {           # name: (one sentence per line, human summary); lines indented further belong to the sentence above
    "news report": ("""
        The city of Norrin will close the old harbour bridge on Monday because engineers found deep cracks
          in its main cables.
        The bridge carries about 40,000 vehicles a day and is the shortest route between the port and the
          hospital.
        Mayor Lena Voss said repairs will take at least five months and cost 12 million euros.
        Drivers must use the northern tunnel, and the city will add ferries for cyclists and pedestrians.
        The cracks were discovered last week during a routine inspection with a new ultrasound scanner.
        Two of the eight main cables have lost almost a third of their strength, the engineers reported.
        The bridge was built in 1961 and was last repaired in 1994.
        Shop owners near the bridge fear that the repairs will drive customers away.
        Rosa Adler, who runs a bakery beside the bridge, expects to lose half of her customers.
        The city has promised the shop owners a relief fund.
        A similar bridge in the nearby town of Elm was closed for a year in 2012.
        A decision on a completely new bridge is planned for next spring.""", """
        Norrin closes its harbour bridge on Monday after engineers found cracks in two main cables.
        Repairs will take at least five months and cost 12 million euros. Drivers must use the
        northern tunnel."""),
    "story with a late point": ("""
        On a cold morning in March, the biologist Ines Karga climbed a ladder to look into a wooden box.
        She had done this every week for nine years, and she no longer expected surprises.
        The box hangs in an oak forest outside Tarm, beside two hundred others.
        Students built the first ones from old wine crates.
        Great tits raise their chicks in the boxes, and caterpillars are their main food.
        Karga weighs the chicks, counts the caterpillars and writes down the temperature.
        At home she feeds the numbers into a model that her brother wrote.
        This year the numbers finally told a clear story.
        Warm springs make the caterpillars appear two weeks earlier than nine years ago.
        The birds lay their eggs only four days earlier, so the chicks hatch after most caterpillars have
          gone.
        Chicks in warm years weigh less, and fewer of them survive the summer.
        Karga concludes that the birds cannot keep up with the warming forest.
        She plans to test whether extra food in April helps the chicks.""", """
        Warm springs make caterpillars appear two weeks earlier, but great tits lay their eggs only
        four days earlier. The chicks hatch too late, weigh less, and fewer survive. The birds
        cannot keep up with the warming forest."""),
    "three merged reports": ("""
        The solar ferry Aurelia crossed Lake Omre on Friday without using a drop of fuel.
        Its 300 solar panels charge a battery of six tonnes.
        Passengers praised the silence on board.
        On Friday the solar ferry Aurelia crossed Lake Omre without any fuel.
        The crossing took four hours, twice as long as a diesel ferry needs.
        The company plans to build ten more solar ferries by 2030.
        Without burning fuel, the solar ferry Aurelia crossed Lake Omre on Friday.
        Solar panels on the roof feed a heavy battery below deck.
        The trip took four hours, twice as long as with the diesel ferry.
        By 2030 the company wants ten more ferries.
        Critics note that a ticket costs twice as much as on the diesel ferry.""", """
        The solar ferry Aurelia crossed Lake Omre on Friday without fuel. It took four hours, twice
        as long as a diesel ferry. The company plans to build ten more by 2030."""),
}
STOP = set("""a an the of in on at to and or for with from by is are was were be been has have had will would can cannot must
that this these those it its their her his she he they them who which so than as more most only about into up down out no
not any one ones other others during near beside after before because between said""".split())


def stems(text):
    """Lowercase words without a plural s."""
    return [w[:-1] if len(w) > 3 and re.search("[^us]s$", w) else w for w in re.findall("[a-z0-9]+", text.lower())]


def content(text): return [w for w in stems(text) if w not in STOP]


def rouge(summary, reference, n):
    """F1 of the shared words (n = 1) or word pairs (n = 2)."""
    def runs(text):
        w = stems(text)
        return Counter(zip(*[w[i:] for i in range(n)]))
    a, b = runs(summary), runs(reference)
    hits = (a & b).total()
    return 2 * hits / (a.total() + b.total())


def similarity_matrix(sentences):
    """Cosine between the TF-IDF vectors of all pairs of sentences."""
    bags = [Counter(content(s)) for s in sentences]
    words = sorted(set().union(*bags))
    counts = np.array([[b[w] for w in words] for b in bags], float)
    X = counts * np.log(1 + len(sentences) / (counts > 0).sum(0))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sim = X @ X.T
    np.fill_diagonal(sim, 0)
    return sim


def pagerank(sim, damping=0.85):
    """Every sentence passes its score on to the sentences it resembles."""
    n, total = len(sim), sim.sum(1, keepdims=True)
    share = np.where(total > 0, sim / np.where(total > 0, total, 1), 1 / n)
    s = np.full(n, 1 / n)
    for _ in range(60):
        s = (1 - damping) / n + damping * share.T @ s
    return s


def pick(score, sim, penalty):
    """Greedy: the best score after subtracting the similarity to the closest sentence already chosen (MMR)."""
    chosen = []
    while len(chosen) < min(SENTENCES, len(score)):
        repeats = sim[:, chosen].max(1) if chosen else 0
        value = score / score.max() - penalty * repeats
        value[chosen] = -np.inf
        chosen.append(int(value.argmax()))
    return chosen


def best_possible(sentences, reference):
    """Cheats by looking at the human summary: the ceiling for copying whole sentences."""
    chosen = []
    while len(chosen) < min(SENTENCES, len(sentences)):
        rest = [i for i in range(len(sentences)) if i not in chosen]
        def value(i): return sum(rouge(" ".join(sentences[j] for j in chosen + [i]), reference, n) for n in (1, 2))
        chosen.append(max(rest, key=value))
    return chosen


# --- compute ------------------------------------------------------------
text, reference = ARTICLES[ARTICLE]
sentences = [" ".join(s.split()) for s in re.split(r"\n {8}(?=\S)", text) if s.strip()]
reference = " ".join(reference.split())
n, sim = len(sentences), similarity_matrix(sentences)
bags = [content(s) for s in sentences]
frequency = Counter(w for b in bags for w in b)
score = {"first": 1 - np.arange(n) / n,
         "words": np.array([np.mean([frequency[w] for w in b]) for b in bags]),     # Luhn's idea
         "network": pagerank(sim),                                                  # TextRank, LexRank
         "best": np.array([rouge(s, reference, 1) for s in sentences])}
summary = {m: pick(s, sim, 0 if m == "first" else PENALTY) for m, s in score.items() if m != "best"}
summary["best"] = best_possible(sentences, reference)
result = {m: [rouge(" ".join(sentences[i] for i in chosen), reference, k) for k in (1, 2)] for m, chosen in summary.items()}
chosen = summary[METHOD]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["text", "text"], ["net", "rouge"]], figsize=(10, 8), layout="constrained")
relative = score[METHOD] / score[METHOD].max()
ax["text"].barh(range(1, n + 1), relative, color=["C2" if i in chosen else "0.8" for i in range(n)], alpha=0.5)
for i, s in enumerate(sentences):
    ax["text"].text(0.01, i + 1, s, va="center", fontsize=8, weight="bold" if i in chosen else "normal")
ax["text"].set(title=f"{ARTICLE}: score of each sentence (green = in the summary)", yticks=range(1, n + 1), xlim=(0, 1.02))
ax["text"].invert_yaxis()
angle = 2 * np.pi * np.arange(n) / n
x, y = np.sin(angle), np.cos(angle)
for i in range(n):
    for j in range(i):
        if sim[i, j] > 0.08 * sim.max():
            ax["net"].plot(x[[i, j]], y[[i, j]], color="0.5", lw=7 * sim[i, j] / sim.max(), alpha=0.4)
    ax["net"].scatter(x[i], y[i], s=250 + 450 * relative[i], color="C2" if i in chosen else "white", edgecolor="0.4", zorder=3)
    ax["net"].text(x[i], y[i], i + 1, ha="center", va="center", weight="bold", zorder=4)
ax["net"].set(title="sentences linked by shared important words", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
ax["net"].axis("off")
for k, color in enumerate(["C0", "C3"]):
    heights = [r[k] for r in result.values()]
    bars = ax["rouge"].bar(np.arange(4) + 0.4 * k - 0.2, heights, 0.38, color=color, label=f"ROUGE-{k + 1}")
    ax["rouge"].bar_label(bars, fmt="%.2f", fontsize=8.5)
ax["rouge"].set_xticks(range(4), result)
ax["rouge"].set(title="overlap with the human summary (F1)", ylim=(0, 1))
ax["rouge"].legend(loc="upper left", ncols=2)

for m, c in summary.items():
    print(f"{m:<8} sentences {str([i + 1 for i in c]):<14} ROUGE-1 {result[m][0]:.2f}   ROUGE-2 {result[m][1]:.2f}")
print(f"strongest repetition in the summary: {sim[np.ix_(chosen, chosen)].max():.2f}")
plt.show()
