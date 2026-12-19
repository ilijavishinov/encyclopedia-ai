"""Building a knowledge graph from text.

A small rule-based extractor: find names, resolve pronouns, extract relations,
merge spellings, combine evidence, and score the result against gold facts.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXT = "curie"          # curie, apollo
MERGE_THRESHOLD = 0.9   # merge names at least this similar
MIN_CONFIDENCE = 0.5
RESOLVE_PRONOUNS = True
UNIFY_RELATIONS = True

TEXTS = {
    "curie": (
        "Marie Curie was born in Warsaw. She studied at the University of Paris. Marie Curie married "
        "Pierre Curie. Pierre Curie was born in Paris. He worked at the University of Paris. M. Curie "
        "discovered polonium. Curie discovered radium. Irène Joliot-Curie is the daughter of Marie "
        "Curie. She married Frédéric Joliot-Curie and worked at the Radium Institute. Marie Curie is "
        "a native of Warsaw. One newspaper claimed that Marie Curie was born in Paris. M. Curie "
        "founded the Radium Institute. Warsaw is the capital of Poland."),
    "apollo": (
        "Neil Armstrong commanded Apollo 11. Armstrong was born in Wapakoneta. He studied at Purdue "
        "University. Buzz Aldrin flew on Apollo 11. Aldrin was born in Glen Ridge. He studied at MIT. "
        "Michael Collins flew on Apollo 11. M. Collins is a native of Rome. Rome is the capital of "
        "Italy. Some people deny that Armstrong walked on the Moon. N. Armstrong walked on the Moon. "
        "B. Aldrin walked on the Moon."),
}
GOLD = {
    "curie": """
        Marie Curie|born in|Warsaw; Marie Curie|studied at|University of Paris;
        Marie Curie|married to|Pierre Curie; Pierre Curie|born in|Paris;
        Pierre Curie|worked at|University of Paris; Marie Curie|discovered|polonium;
        Marie Curie|discovered|radium; Irène Joliot-Curie|child of|Marie Curie; Warsaw|capital of|Poland;
        Irène Joliot-Curie|married to|Frédéric Joliot-Curie; Irène Joliot-Curie|worked at|Radium Institute;
        Marie Curie|founded|Radium Institute""",
    "apollo": """
        Neil Armstrong|commanded|Apollo 11; Neil Armstrong|born in|Wapakoneta; Buzz Aldrin|flew on|Apollo 11;
        Neil Armstrong|studied at|Purdue University; Buzz Aldrin|born in|Glen Ridge;
        Buzz Aldrin|studied at|MIT; Michael Collins|flew on|Apollo 11;
        Michael Collins|born in|Rome; Rome|capital of|Italy;
        Neil Armstrong|walked on|Moon; Buzz Aldrin|walked on|Moon"""}
PHRASES = {             # phrase between two names -> relation
    "was born in": "born in", "is a native of": "born in", "studied at": "studied at",
    "married": "married to", "worked at": "worked at", "discovered": "discovered",
    "is the daughter of": "child of",
    "founded": "founded", "is the capital of": "capital of"}
WORD = r"[A-ZÉ]\w+(?:-[A-Z]\w+)*"                           # a capitalised word, possibly with hyphens
NAME = re.compile(rf"\b(?:[A-Z]\. )?{WORD}(?: (?:of )?(?:{WORD}|\d+))*|\bpolonium\b|\bradium\b")
HEDGE = re.compile(r"\b(claim\w*|deny|denied|allegedly|never|not)\b")


def extract(text, resolve_pronouns):
    """Facts (subject, phrase, object, reliability) from every sentence."""
    facts, hero = [], None                                  # hero = subject of the last sentence
    for sentence in re.split(r"(?<=\w\w[.]) ", text):
        found = [(m.group(), *m.span()) for m in NAME.finditer(sentence)]
        mentions = [m for m in found if m[0] not in ("One", "Some")]
        pronoun = mentions[0][0] in ("He", "She")
        if pronoun and resolve_pronouns:
            mentions[0] = (hero, *mentions[0][1:])
        for (left, _, end), (right, start, _) in zip(mentions, mentions[1:]):
            phrase = re.sub(r" the$", "", sentence[end:start].strip())
            if phrase.startswith("and "):                   # "She married X and worked at Y"
                left, phrase = mentions[0][0], phrase[4:]
            reliability = 0.3 if HEDGE.search(sentence) else 0.8 if phrase in PHRASES else 0.5
            facts.append((left, phrase, right, reliability))
        if not pronoun and not HEDGE.search(sentence):
            hero = mentions[0][0]
    return facts


def words(name):
    return re.split(r"[ -]", name.lower().replace(" of ", " "))


def similarity(a, b):
    """Dice coefficient on words; an initial counts 0.8 of a match."""
    x, y, matched = words(a), words(b), 0
    n = len(x) + len(y)
    for w in x:
        score = [1 if w == v else 0.8 if "." in w + v and w[0] == v[0] else 0 for v in y]
        if score and max(score) > 0:
            matched += max(score)
            y.pop(int(np.argmax(score)))
    return 2 * matched / n


def assemble(facts, threshold, min_confidence, unify):
    """Merge names (chains included), combine the evidence of repeated facts, drop weak ones."""
    names = list(dict.fromkeys(n for s, _, o, _ in facts for n in (s, o)))
    group = {n: {n} for n in names}
    for a in names:
        for b in names:
            if similarity(a, b) >= threshold - 1e-9 and group[a] is not group[b]:
                group[a] |= group[b]
                group.update(dict.fromkeys(group[b], group[a]))
    # a card is named after its longest member (ties: the one that occurs most often in the facts)
    uses = {n: sum(n in (s, o) for s, _, o, _ in facts) for n in names}

    def rank(name):
        return sum(len(w) > 2 for w in words(name)), uses[name]

    card = {n: max(sorted(group[n], key=names.index), key=rank) for n in names}
    wrong = {}
    for s, phrase, o, p in facts:
        if card[s] != card[o]:
            key = (card[s], PHRASES.get(phrase, phrase) if unify else phrase, card[o])
            wrong[key] = wrong.get(key, 1) * (1 - p)        # noisy-or: wrong only if every mention is wrong
    return {k: 1 - q for k, q in wrong.items() if 1 - q >= min_confidence - 1e-9}


def f1(graph, gold):
    right = len(gold & graph.keys())
    return 2 * right / (len(graph) + len(gold))


# --- compute ------------------------------------------------------------
gold = {tuple(x.strip() for x in fact.split("|")) for fact in GOLD[TEXT].split(";")}
facts = extract(TEXTS[TEXT], RESOLVE_PRONOUNS)
graph = assemble(facts, MERGE_THRESHOLD, MIN_CONFIDENCE, UNIFY_RELATIONS)
grid = np.linspace(0.4, 1, 61)
curves = {"names as they are": (False, 0.0), "+ pronouns": (True, 0.0),
          "+ confidence filter": (True, MIN_CONFIDENCE)}

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.2), width_ratios=[1.5, 1], layout="constrained")
nodes = list(dict.fromkeys(n for s, _, o in graph for n in (s, o)))
degree = {n: sum(n in (s, o) for s, _, o in graph) for n in nodes}
hub = max(nodes, key=degree.get)                            # the best connected node goes in the middle
ring = [n for n in nodes if n != hub]
angle = dict(zip(ring, np.linspace(0, 2 * np.pi, len(ring), endpoint=False)))
at = {hub: np.zeros(2), **{n: np.array([np.cos(t), np.sin(t)]) for n, t in angle.items()}}
for s, r, o in graph:
    color = "C2" if (s, r, o) in gold else "C7"
    left.annotate("", at[o], at[s],
                  arrowprops=dict(arrowstyle="->", color=color, lw=1.6, shrinkA=16, shrinkB=16))
    left.text(*(0.5 * at[s] + 0.5 * at[o]), r, color=color, fontsize=8, ha="center", va="center",
              bbox=dict(fc="white", ec="none", pad=0.8))
for n in nodes:
    left.text(*at[n], n, ha="center", va="center", fontsize=9, weight="bold",
              bbox=dict(fc="#dbe9fb", ec="C0", boxstyle="round"))
left.set(title="extracted graph (green = right, red = wrong)", xlim=(-1.3, 1.3), ylim=(-1.15, 1.15))
left.axis("off")
for name, (pronouns, confidence) in curves.items():
    raw = extract(TEXTS[TEXT], pronouns)
    right.plot(grid, [f1(assemble(raw, t, confidence, UNIFY_RELATIONS), gold) for t in grid], label=name)
right.axvline(MERGE_THRESHOLD, color="k", ls=":", lw=1)
right.set(title="too strict splits people, too loose glues them",
          xlabel="merge threshold for names", ylabel="F1", ylim=(0, 1.03))
right.legend()

hits = gold & graph.keys()
print(f"facts kept {len(graph)}, right {len(hits)} of {len(gold)} gold facts")
print(f"precision {len(hits) / max(1, len(graph)):.2f}   recall {len(hits) / len(gold):.2f}   "
      f"F1 {f1(graph, gold):.2f}")
for k in sorted(graph.keys() - gold):
    print("  wrong:", " | ".join(k), f"(confidence {graph[k]:.2f})")
for k in sorted(gold - graph.keys()):
    print("  missed:", " | ".join(k))
plt.show()
