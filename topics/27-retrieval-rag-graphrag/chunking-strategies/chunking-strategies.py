"""Chunking strategies: where to cut a document before indexing it.

Cuts a small invented guidebook in six ways, searches it with 24 questions and counts
how often the sentence with the answer reaches the LLM within a fixed number of words.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRATEGY = "fixed"  # fixed, headings, semantic, parent-child, contextual, late
CHUNK_SIZE = 40     # words
BUDGET = 60         # words given to the LLM
OVERLAP = 0.2       # share of a fixed-size chunk that is repeated in the next one
QUESTION = "When did the Heron Bridge open?"

GUIDEBOOK = """
# The Kestrel Bridge
The Kestrel Bridge links the town of Pellmar with the island of Saro. It was designed by Ada Voss and took
four years to build. It opened in 1903 with a parade of brass bands. The deck is made of larch planks that
are replaced every nine years. The toll is two copper coins for carts, while walkers cross for free.
# The honey festival
The honey festival fills the streets of Pellmar on the last Sunday of August. It honours the bees that
pollinate the lavender fields. Children carry paper bees on long poles after dark. The baker of the best
cake wins a silver spoon. It was cancelled only once, because of the great flood of 1926.
# The Pellmar ferry
The Pellmar ferry leaves from the north pier every hour between six and ten. It carries sixty passengers and
nine bicycles. A crossing takes twenty minutes in calm weather. Tickets are sold on board by the steward. It
was converted from steam to electric power in 1988.
# The Heron Bridge
The Heron Bridge spans the gorge behind the village of Tarn. It was designed by Olaf Brandt and took eleven
months to build. It opened in 1948 on a rainy morning without any ceremony. The deck hangs from forty steel
cables that are checked every spring. The toll was abolished after a protest by the farmers.
# The lantern festival
The lantern festival takes place in Tarn on the first night of winter. It remembers the miners who were lost
in the storm of 1889. Families float paper boats with candles down the river. The maker of the brightest
boat wins a woollen cloak. It was cancelled twice, both times because the river was frozen.
# The Tarn cable car
The Tarn cable car climbs from the market square to the old mine. It carries twelve passengers and no
bicycles. A ride takes seven minutes when there is no wind. Tickets are sold at the bakery next door. It was
converted from diesel to electric power in 2004.
# The Otter Bridge
The Otter Bridge crosses the harbour canal of Saro. It was designed by the sisters Ines and Marta Moreno and
took two years to build. It opened in 1971 to let fishing boats pass at night. The deck swings sideways on a
single pillar that is greased every week. The toll is paid by boats only, in fresh fish.
# The salt festival
The salt festival is held on the beach of Saro at midsummer. It celebrates the end of the salt harvest.
Teams carry heavy sacks across the sand. The fastest team wins a barrel of plum brandy. It was cancelled in
1944 because of the war.
# The Saro tram
The Saro tram runs from the harbour to the lighthouse on the western cliff. It carries thirty passengers and
their luggage. A trip takes fifteen minutes along the coast. Tickets are sold by the lighthouse keeper. It
was converted from horse to electric power in 1931.
"""
# questions with the position of the answer sentence inside its section
TEMPLATES = [(["Kestrel Bridge", "Heron Bridge", "Otter Bridge"],
              [("Who designed the {}?", 1), ("When did the {} open?", 2),
               ("What is the toll on the {}?", 4)]),
             (["honey festival", "lantern festival", "salt festival"],
              [("What can you win at the {}?", 3), ("Why was the {} cancelled?", 4)]),
             (["Pellmar ferry", "Tarn cable car", "Saro tram"],
              [("How many passengers does the {} carry?", 1), ("Where are tickets for the {} sold?", 3),
               ("When was the {} converted to electric power?", 4)])]
STOP_WORDS = set("""the a an of in on is are was were and by to from its it what where which who how when why
does do did for at with no or be has have that so up can may they them their while there much many often long
far since happens one only""".split())


# --- text to vectors: TF-IDF weighted word counts --------------------------
def tokens(text):
    words = [w for w in re.findall("[a-z0-9]+", text.lower()) if w not in STOP_WORDS]
    return [re.sub("(?<=...)(ing|ed|es|s|e)$", "", w) for w in words]   # crude stemming


sections = [s.strip().split("\n", 1) for s in GUIDEBOOK.split("# ")[1:]]
titles = [title for title, _ in sections]
sentences = [(s.split(), i) for i, (_, body) in enumerate(sections) for s in re.findall(r"[^.]+\.", body)]
section_of = [i for _, i in sentences]
words = [w for s, _ in sentences for w in s]
start = np.cumsum([0] + [len(s) for s, _ in sentences])      # first word of every sentence
n_words, n_sent = len(words), len(sentences)
questions = {q.format(name): titles.index("The " + name) * 5 + k
             for names, qs in TEMPLATES for name in names for q, k in qs}
vocabulary = {t: i for i, t in enumerate(sorted(set(tokens(" ".join([*words, *titles, *questions])))))}


def count(text):
    return np.bincount([vocabulary[t] for t in tokens(text)], minlength=len(vocabulary)).astype(float)


def unit(v):
    return v * idf / (np.linalg.norm(v * idf) or 1)


S = np.array([count(" ".join(s)) for s, _ in sentences])
idf = np.log(1 + n_sent / (1 + (S > 0).sum(0)))


# --- where to cut: lists of (first word, end) ------------------------------
def cut_fixed(size):
    step, spans, a = max(1, round(size * (1 - OVERLAP))), [], 0
    while not spans or spans[-1][1] < n_words:
        spans.append((a, min(n_words, a + size)))
        a += step
    return spans


def cut_at_headings(size):
    """Whole sentences, never across a heading."""
    cuts = [0]
    for i in range(1, n_sent):
        if start[i + 1] - start[cuts[-1]] > size or section_of[i] != section_of[cuts[-1]]:
            cuts.append(i)
    return [(start[a], start[b]) for a, b in zip(cuts, cuts[1:] + [n_sent])]


def cut_semantic(size):
    """Between size/2 and size words, cut where the two sentences before and after are least alike."""
    link = [1] + [round(unit(S[max(0, i - 2):i].sum(0)) @ unit(S[i:i + 2].sum(0)), 6)
                  for i in range(1, n_sent)]
    cuts = [0]
    while cuts[-1] < n_sent:
        a = cuts[-1]
        fits = [i for i in range(a + 1, n_sent + 1) if start[i] - start[a] <= size] or [a + 1]
        good = [i for i in fits if start[i] - start[a] >= size / 2] or fits[-1:]
        cuts.append(n_sent if fits[-1] == n_sent else min(good, key=lambda i: (link[i], -i)))
    return [(start[a], start[b]) for a, b in zip(cuts, cuts[1:])]


def build_index(strategy, size):
    """(vector, span that was embedded, span given to the LLM) for every entry."""
    if strategy in ("fixed", "semantic"):
        spans = cut_fixed(size) if strategy == "fixed" else cut_semantic(size)
        return [(unit(count(" ".join(words[a:b]))), (a, b), (a, b)) for a, b in spans]
    spans = cut_at_headings(size)
    if strategy == "parent-child":        # search single sentences, return the chunk around them
        parent = [next(s for s in spans if s[0] <= start[i] < s[1]) for i in range(n_sent)]
        return [(unit(S[i]), (start[i], start[i + 1]), parent[i]) for i in range(n_sent)]
    index = []
    for a, b in spans:
        v, i, j = count(" ".join(words[a:b])), np.searchsorted(start, a), np.searchsorted(start, b) - 1
        if strategy == "contextual":      # the section title is glued to the chunk
            v += count(titles[section_of[i]])
        if strategy == "late":            # the chunk has "seen" its surroundings, fading with distance
            distance = np.maximum(i - np.arange(n_sent), np.arange(n_sent) - j)
            v += np.where(distance > 0, 0.5 * np.exp(-(distance - 1) / 2), 0) @ S
        index.append((unit(v), (a, b), (a, b)))
    return index


def retrieve(index, question):
    """Best chunks first until the word budget is full."""
    score = np.array([v @ unit(count(question)) for v, _, _ in index]).round(9)
    given, used = [], 0
    for i in np.argsort(-score, kind="stable"):
        a, b = index[i][2]
        if any(g[0] == a for g in given):
            continue
        if given and used + b - a > BUDGET:
            break
        given.append((a, min(b, a + BUDGET)))
        used += min(b - a, BUDGET)
    return score, given


def found(given, sentence):
    return any(a <= start[sentence] and b >= start[sentence + 1] for a, b in given)


def hit_rate(strategy, size):
    index = build_index(strategy, size)
    return np.mean([found(retrieve(index, q)[1], s) for q, s in questions.items()])


# --- compute ------------------------------------------------------------
COLORS = {"fixed": "C3", "headings": "C0", "semantic": "C6", "parent-child": "C2",
          "contextual": "C1", "late": "C4"}
sizes = np.arange(10, 121, 5)
curves = {s: [hit_rate(s, size) for size in sizes] for s in COLORS}
index = build_index(STRATEGY, CHUNK_SIZE)
score, given = retrieve(index, QUESTION)
answer = questions[QUESTION]

# --- draw ---------------------------------------------------------------
fig, (ax, low) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
for (_, (a, b), out), s in zip(index, score):
    chosen = any(g[0] == out[0] for g in given)
    ax.bar(a, s, b - a, align="edge", color="C0" if chosen else "0.6", alpha=0.8 if chosen else 0.4,
           edgecolor="white")
ax.axvspan(start[answer], start[answer + 1], color="C1", alpha=0.3)
for i, title in enumerate(titles):
    ax.axvline(start[5 * i], color="0.6", lw=0.8, ls=":")
    ax.text((start[5 * i] + start[5 * i + 5]) / 2, 1.01, title[4:].replace(" ", "\n", 1), fontsize=8,
            ha="center", va="bottom", transform=ax.get_xaxis_transform())
ax.set(xlabel="position in the guidebook (words)", ylabel="similarity to the question", xlim=(0, n_words),
       ylim=(0, 1.3 * max(score)))
ax.text(0.01, 0.97, f"{QUESTION}\nblue: given to the LLM, orange: the answer", fontsize=9, va="top",
        transform=ax.transAxes)
for name, curve in curves.items():
    low.plot(sizes, curve, color=COLORS[name], lw=3 if name == STRATEGY else 1.5, label=name)
low.axvline(CHUNK_SIZE, color="k", lw=0.8, ls="--")
low.set(xlabel="chunk size (words)", ylabel=f"answers found within {BUDGET} words", ylim=(0, 1.05))
fig.legend(*low.get_legend_handles_labels(), ncols=6, loc="outside lower center")

verdict = "found" if found(given, answer) else "missed"
print(f"{STRATEGY}, {CHUNK_SIZE} words: {len(index)} vectors, answer {verdict}")
for a, b in given:
    print("  >", " ".join(words[a:b])[:90], "...")
show = [10, 20, 40, 60, 80]
print(f"answers found with {BUDGET} words   " + "".join(f"S={s:<6}" for s in show))
for name, curve in curves.items():
    print(f"  {name:<28}" + "".join(f"{curve[list(sizes).index(s)]:<8.0%}" for s in show))
plt.show()
