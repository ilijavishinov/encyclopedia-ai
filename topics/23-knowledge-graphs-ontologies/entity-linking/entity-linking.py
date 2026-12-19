"""Entity linking & disambiguation.

Links every name of a sentence to an entity by popularity, fit with the sentence
and coherence of the whole set of choices (Milne-Witten relatedness).
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SENTENCE = 0          # which sentence to show, 0 to 15
BETA = 1.0            # weight of the fit with the sentence
GAMMA = 1.0           # weight of the coherence
NIL_BELOW = 0.65      # answer "not in the knowledge base" below this score
USE_POPULARITY = True
SEED = 11

# name: candidates as "entity | popularity | description | topic number-of-linking-pages ..."
CANDIDATES = {
    "Paris": ["Paris, France|.88|capital city france seine museum visited flew hotel|france 40 city 30",
              "Paris Hilton|.07|celebrity heiress hotel television party|celeb 36 hotel 12",
              "Paris of Troy|.05|prince trojan war myth arrow|myth 36"],
    "Helen": ["Helen of Troy|.45|queen sparta beauty war myth|myth 34",
              "Helen Hunt|.35|actress film oscar role|celeb 28 film 24",
              "Helen, Georgia|.20|town georgia mountain tourists|town 30"],
    "Troy": ["Troy (ancient)|.45|ancient city siege walls horse myth|myth 42",
             "Troy, New York|.35|city mayor hudson steel bridge|town 36",
             "Troy (film)|.20|film actor cinema battle|film 34 myth 6"],
    "Jordan": ["Jordan (country)|.60|country kingdom king desert border|mideast 40 state 14",
               "Michael Jordan|.36|basketball player scored points dunk|basket 42",
               "Michael I. Jordan|.04|statistics machine learning graphical models professor|ml 34 uni 8"],
    "Chicago": ["Chicago (city)|.80|city lake skyscraper airport|city 34 town 12",
                "Chicago Bulls|.10|basketball team season game won|basket 44",
                "Chicago (musical)|.10|musical stage jazz dance|film 20 music 14"],
    "Berkeley": ["Berkeley (city)|.50|city bay california hills|town 34",
                 "UC Berkeley|.40|university research professor campus|uni 40 ml 14",
                 "George Berkeley|.10|philosopher bishop idealism|philo 34"],
    "Mercury": ["Mercury (planet)|.50|planet orbit crater smallest|astro 42",
                "Mercury (metal)|.30|metal liquid thermometer toxic|chem 42",
                "Freddie Mercury|.20|singer voice rock songs piano|music 40"],
    "Sun": ["Sun (star)|.70|star light heat planet|astro 46",
            "The Sun (newspaper)|.30|newspaper tabloid headline british|press 36"],
    "Venus": ["Venus (planet)|.55|planet atmosphere hot orbit|astro 40",
              "Venus (goddess)|.30|goddess love roman myth|myth 28",
              "Venus Williams|.15|tennis player sister serve final|tennis 36"],
    "Queen": ["Elizabeth II|.52|monarch palace reign britain|royal 42 state 10",
              "Queen (band)|.48|band rock concert album|music 46"],
    "Wembley": ["Wembley Stadium|.60|stadium concert match football|football 30 music 14",
                "Wembley (district)|.40|district london suburb|city 28"],
    "Java": ["Java (language)|.60|programming language code software learn|prog 42",
             "Java (island)|.40|island indonesia volcano rice village|indo 42"],
    "Sumatra": ["Sumatra|.90|island indonesia tiger forest|indo 40",
                "Sumatra coffee|.10|coffee bean roast cup|food 26 indo 8"],
    "Python": ["Python (language)|.70|programming language code script learn|prog 44",
               "Python (snake)|.18|snake swallowed prey constrictor|animal 36 indo 5",
               "Monty Python|.12|comedy sketch television british|film 26"],
    "Apple": ["Apple (company)|.70|computer phone software company|tech 46",
              "Apple (fruit)|.30|fruit tree pie orchard|food 42"],
    "Jobs": ["Steve Jobs|.65|founder computer visionary company|tech 40",
             "Employment|.35|work salary labour market|econ 38"]}
# sentence: index of the right candidate for every name, None = in no encyclopedia
SENTENCES = [
    ("Paris carried Helen off to Troy.", 2, 0, 0),
    ("Jordan scored 45 points and Chicago won the game.", 1, 1),
    ("Jordan came to Berkeley in 1998 to work on graphical models.", 2, 1),
    ("The king of Jordan visited Paris.", 0, 0),
    ("Mercury moves around the Sun faster than Venus.", 0, 0, 0),
    ("Mercury wrote songs for Queen and filled Wembley.", 2, 1, 0),
    ("Java lies east of Sumatra.", 1, 0), ("Most students learn Python before Java.", 0, 0),
    ("A Python swallowed a goat in a village on Java.", 1, 1), ("Apple brought Jobs back in 1997.", 0, 0),
    ("Paris flew to Chicago to open a hotel.", 1, 0), ("Helen won an Oscar for this role.", 1),
    ("The mayor of Troy opened a bridge over the Hudson.", 1), ("Venus beat her sister in the final.", 2),
    ("Jordan from the flat upstairs fixed my bicycle.", None), ("My cousin Helen is moving house.", None)]
PAGES = 4000                                   # size of the simulated encyclopedia

# --- the knowledge base: popularity, description, and which pages link to each entity ---
rng = np.random.default_rng(SEED)
pool, KB = {}, {}
for name, rows in CANDIDATES.items():
    KB[name] = []
    for title, popularity, description, topics in (r.split("|") for r in rows):
        inlinks, parts = set(), topics.split()
        for topic, n in zip(parts[::2], parts[1::2]):      # one topic = one pool of linking pages
            start = pool.setdefault(topic, 90 * len(pool))
            inlinks |= set(start + rng.choice(90, int(n), replace=False))
        KB[name].append((title, float(popularity), set(description.split()), inlinks))


def relatedness(a, b):
    """Milne-Witten: overlap of the linking pages, on a log scale, compared with chance."""
    both = len(a & b)
    if both == 0:
        return 0
    large, small = max(len(a), len(b)), min(len(a), len(b))
    return max(0, 1 - (np.log(large) - np.log(both)) / (np.log(PAGES) - np.log(small)))


def prepare(sentence):
    """Names, popularity and fit of their candidates, and the relatedness of all pairs of candidates."""
    tokens = sentence.replace(".", "").split()
    names = [t for t in tokens if t in KB]
    context = {t.lower() for t in tokens if t not in KB and len(t) > 3 and t.isalpha()}
    popularity = [np.array([e[1] for e in KB[n]]) for n in names]
    fit = [np.array([len(e[2] & context) / np.sqrt(len(e[2]) * max(1, len(context))) for e in KB[n]])
           for n in names]
    related = {(i, j): np.array([[relatedness(a[3], b[3]) for b in KB[m]] for a in KB[n]])
               for i, n in enumerate(names) for j, m in enumerate(names) if i != j}
    return names, popularity, fit, related


def link(document, beta, gamma, nil_below):
    """Try every combination of candidates and keep the one with the highest total score."""
    names, popularity, fit, related = document
    n = len(names)
    alone = [USE_POPULARITY * p + beta * f for p, f in zip(popularity, fit)]

    def coherence(choice, i):
        return sum(related[i, j][choice[i], choice[j]] for j in range(n) if j != i) / max(1, n - 1)

    def total(choice):
        return sum(alone[i][c] + gamma * coherence(choice, i) for i, c in enumerate(choice))

    best = max(product(*[range(len(a)) for a in alone]), key=total)
    scores = [alone[i][c] + gamma * coherence(best, i) for i, c in enumerate(best)]
    return best, [c if s >= nil_below else None for c, s in zip(best, scores)], coherence


def accuracy(beta, gamma, nil_below):
    right = [a == b for d, (_, *gold) in zip(documents, SENTENCES)
             for a, b in zip(link(d, beta, gamma, nil_below)[1], gold)]
    return np.sum(right), len(right)


# --- compute ------------------------------------------------------------
documents = [prepare(s[0]) for s in SENTENCES]
weights = np.arange(0, 3.01, 0.25)
grid = np.array([[accuracy(b, g, NIL_BELOW)[0] for b in weights] for g in weights]) / accuracy(0, 0, 0)[1]
names, popularity, fit, related = documents[SENTENCE]
best, answer, coherence = link(documents[SENTENCE], BETA, GAMMA, NIL_BELOW)
gold = SENTENCES[SENTENCE][1:]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1.4, 1], layout="constrained")
labels, y = [], 0
for i, name in enumerate(names):
    for c, entity in enumerate(KB[name]):
        # coherence of candidate c if the other names keep their best choice
        parts = [USE_POPULARITY * popularity[i][c], BETA * fit[i][c],
                 GAMMA * coherence(best[:i] + (c,) + best[i + 1:], i)]
        for k, color in enumerate(["C0", "C1", "C2"]):
            left.barh(y, parts[k], left=sum(parts[:k]), color=color, height=0.7)
        mark = " (right)" if gold[i] == c else ""
        left.text(sum(parts) + 0.02, y, ("<- chosen" if answer[i] == c else "") + mark,
                  va="center", fontsize=8.5)
        labels.append(f"{name}: {entity[0]}")
        y += 1
    y += 0.5
ticks = [p.get_y() + 0.35 for p in left.patches[::3]]
left.set_yticks(ticks, labels)
left.set(title=SENTENCES[SENTENCE][0], xlabel="score")
left.margins(x=0.22)
left.invert_yaxis()
left.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in ("C0", "C1", "C2")],
            ["popularity", "fit x beta", "coherence x gamma"])
image = right.pcolormesh(weights, weights, grid)
right.plot(BETA, GAMMA, "o", ms=11, mfc="none", mec="C1", mew=2.5)
right.grid(False)
right.set(title="share of all names linked correctly", xlabel="beta (sentence fit)",
          ylabel="gamma (coherence)")
fig.colorbar(image, ax=right)

for text, args in [("popularity only", (0, 0, 0)), ("+ coherence", (0, GAMMA, 0)),
                   ("+ sentence fit", (BETA, 0, 0)),
                   ("both", (BETA, GAMMA, 0)), ("both + NIL", (BETA, GAMMA, NIL_BELOW))]:
    print(f"{text:<17}{accuracy(*args)[0]:>3} of {accuracy(*args)[1]} names right")
print("mistakes left:")
for d, (text, *truth) in zip(documents, SENTENCES):
    for name, got, want in zip(d[0], link(d, BETA, GAMMA, NIL_BELOW)[1], truth):
        if got != want:
            print(f"  {text}  {name} -> {'NIL' if got is None else KB[name][got][0]}")
plt.show()
