"""Taxonomies, thesauri & SKOS: searching for concepts instead of words.

Simulates a small medical library, expands a search with synonyms and narrower, related
or broader concepts from a thesaurus, and measures recall and precision.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CONCEPT = "cardiovascular disorders"  # any key of THESAURUS
SYNONYMS = True          # also search the alternative labels
LEVELS_DOWN = 2          # how many steps to follow "narrower", 0 to 2
RELATED = False          # add "see also" concepts
ONE_STEP_UP = False      # add the broader concept
SEED = 1                 # the simulated library

THESAURUS = {            # preferred label: (alternative labels, broader, related)
    "diseases": (["illness"], [], []),
    "cardiovascular disorders": (["heart trouble"], ["diseases"], []),
    "respiratory disorders": (["lung trouble"], ["diseases"], []),
    "infections": (["infectious diseases"], ["diseases"], []),
    "heart attack": (["myocardial infarction", "MI"], ["cardiovascular disorders"], ["aspirin"]),
    "stroke": (["cerebrovascular accident"], ["cardiovascular disorders"], ["aspirin"]),
    "hypertension": (["high blood pressure"], ["cardiovascular disorders"], []),
    "asthma": ([], ["respiratory disorders"], ["inhalers"]),
    "influenza": (["flu", "grippe"], ["respiratory disorders", "infections"], ["vaccines"]),
    "pneumonia": ([], ["respiratory disorders", "infections"], []),
    "measles": (["rubeola"], ["infections"], ["vaccines"]),
    "aspirin": (["acetylsalicylic acid"], ["treatments"], ["heart attack", "stroke"]),
    "inhalers": (["puffers"], ["treatments"], ["asthma"]),
    "vaccines": (["immunisation", "shots"], ["treatments"], ["influenza", "measles"]),
    "treatments": (["therapies"], [], []),
}


def labels(concept):
    return [concept, *THESAURUS[concept][0]]


def narrower(concept, levels=9):
    """The concept and everything up to so many steps below it (skos:narrowerTransitive)."""
    found, layer = {concept}, {concept}
    for _ in range(levels):
        layer = {c for c, (_, broader, _) in THESAURUS.items() if layer & set(broader)}
        found |= layer
    return found


def make_library(rng):
    """Each record is about one concept and uses some name for it, plus some side remarks."""
    topics = [c for c in THESAURUS if c not in ("treatments", "diseases")]
    records = [("swimming", {"stroke"})] * 40            # the same word with another meaning
    for _ in range(560):
        c = rng.choice(topics)
        alternatives, broader, related = THESAURUS[c]
        words = {rng.choice(alternatives) if alternatives and rng.random() < 0.5 else c}
        if rng.random() < 0.25:
            words.add(rng.choice(labels(c)))
        if rng.random() < 0.2:
            words.add(rng.choice(broader))
        if related and rng.random() < 0.25:
            words.add(rng.choice(labels(rng.choice(related))))
        if rng.random() < 0.06:
            words.add(rng.choice(labels(rng.choice(list(THESAURUS)))))
        records.append((c, words))
    return records


def search(library, concept, synonyms, down, related=False, up=False):
    concepts = narrower(concept, down)
    if related:
        concepts |= {r for c in concepts for r in THESAURUS[c][2]}
    if up:
        concepts |= set(THESAURUS[concept][1])
    words = {w for c in concepts for w in (labels(c) if synonyms else [c])}
    found = np.array([bool(words & text) for _, text in library])
    relevant = np.array([topic in narrower(concept) for topic, _ in library])
    hits = (found & relevant).sum()
    return hits / relevant.sum(), hits / max(1, found.sum()), words


# --- compute ------------------------------------------------------------
library = make_library(np.random.default_rng(SEED))
recall, precision, words = search(library, CONCEPT, SYNONYMS, LEVELS_DOWN, RELATED, ONE_STEP_UP)
stages = {"word only": (False, 0), "+ synonyms": (True, 0), "+ one level down": (True, 1),
          "+ all levels": (True, 2), "+ related": (True, 2, True), "+ one step up": (True, 2, True, True)}
path = {name: search(library, CONCEPT, *how)[:2] for name, how in stages.items()}
table = np.array([[search(library, CONCEPT, syn, down)[0] for down in (0, 1, 2)] for syn in (False, True)])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
left.plot(*zip(*path.values()), color="0.6", ls="--", lw=1)
for i, (name, (r, p)) in enumerate(path.items()):
    left.plot(r, p, "o", ms=9, color=f"C{i}", label=name)
left.plot(recall, precision, "o", ms=17, mfc="none", mec="k", mew=2, label="your setting")
left.set(title=f'search for "{CONCEPT}"', xlabel="recall", ylabel="precision", xlim=(0, 1.04), ylim=(0, 1.05))
left.legend(loc="lower left")

x = np.arange(3)
for row, (label, color) in enumerate([("preferred labels only", "C0"), ("with synonyms", "C1")]):
    bars = right.bar(x + 0.4 * row - 0.2, table[row], 0.38, color=color, label=label)
    right.bar_label(bars, fmt="{:.0%}")
right.set(title="synonyms and narrower concepts multiply", xlabel="levels down", ylabel="recall",
          xticks=x, ylim=(0, 1.25))
right.legend(ncols=2, loc="upper center")

print(f"words searched   {len(words)}: {', '.join(sorted(words))}")
print(f"recall           {recall:.0%}")
print(f"precision        {precision:.0%}")
for name, (r, p) in path.items():
    print(f"  {name:<17} recall {r:>4.0%}, precision {p:.0%}")
plt.show()
