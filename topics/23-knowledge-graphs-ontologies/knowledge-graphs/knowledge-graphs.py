"""Knowledge graphs & triples: what does a missing fact mean?

Stores real facts about the Curie family as triples, answers a question with holes, then
compares the closed-world and open-world reading of everything that is not stored.
"""
from itertools import combinations, permutations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PATTERN = ("Marie", None, None)  # subject, relation, object; None is a hole that matches anything
STORED = 12                      # how many of the 17 true facts were written down (0 to 17)
TWO_RULES = True                 # also know "one birthplace per person, one capital per country"?
SEED = 1                         # decides which facts are missing

TRUE_FACTS = [
    ("Marie", "born in", "Warsaw"), ("Pierre", "born in", "Paris"), ("Irène", "born in", "Paris"),
    ("Frédéric", "born in", "Paris"), ("Becquerel", "born in", "Paris"),
    ("Warsaw", "capital of", "Poland"), ("Paris", "capital of", "France"),
    ("Marie", "married to", "Pierre"), ("Irène", "married to", "Frédéric"),
    ("Irène", "child of", "Marie"), ("Irène", "child of", "Pierre"),
    ("Marie", "won", "Nobel Physics"), ("Pierre", "won", "Nobel Physics"),
    ("Becquerel", "won", "Nobel Physics"), ("Marie", "won", "Nobel Chemistry"),
    ("Irène", "won", "Nobel Chemistry"), ("Frédéric", "won", "Nobel Chemistry"),
]
PLACE = {"Becquerel": (.12, .64), "Pierre": (.38, .64), "Marie": (.65, .64), "Irène": (.5, .37),
         "Frédéric": (.88, .36), "Paris": (.37, .1), "Warsaw": (.92, .66), "France": (.07, .1),
         "Poland": (.92, .94), "Nobel Physics": (.26, .94), "Nobel Chemistry": (.6, .94)}
COLOR = {"born in": "C0", "capital of": "C2", "married to": "C4", "child of": "C6", "won": "C1"}

# every sensible yes/no question: the right kind of thing in each position
PEOPLE = ["Marie", "Pierre", "Irène", "Frédéric", "Becquerel"]
QUESTIONS = ([(p, "born in", c) for p in PEOPLE for c in ("Paris", "Warsaw")]
             + [(p, "won", n) for p in PEOPLE for n in ("Nobel Physics", "Nobel Chemistry")]
             + [(p, "child of", q) for p, q in permutations(PEOPLE, 2)]
             + [(p, "married to", q) for p, q in combinations(PEOPLE, 2)]
             + [(c, "capital of", k) for c in ("Paris", "Warsaw") for k in ("France", "Poland")])


def is_stored(graph, fact):
    s, p, o = fact
    return fact in graph or (p == "married to" and (o, p, s) in graph)  # marriage works both ways


def ruled_out(graph, fact):
    """Can we conclude "no" because another stored fact already fills the only place?"""
    s, p, o = fact
    if p == "born in":
        return any(p2 == p and s2 == s and o2 != o for s2, p2, o2 in graph)
    if p == "capital of":
        return any(p2 == p and (s2 == s) != (o2 == o) for s2, p2, o2 in graph)
    return False


def match(graph, pattern):
    """All triples that agree with the pattern in every position that is not a hole."""
    return [t for t in graph if all(want is None or want == have for want, have in zip(pattern, t))]


# --- compute ------------------------------------------------------------
order = np.random.default_rng(SEED).permutation(len(TRUE_FACTS))
graphs = [{TRUE_FACTS[i] for i in order[:k]} for k in range(len(TRUE_FACTS) + 1)]
truth, n = set(TRUE_FACTS), len(QUESTIONS)

closed_wrong = np.array([sum(is_stored(truth, q) and not is_stored(g, q) for q in QUESTIONS) for g in graphs])
unknown = np.array([sum(not is_stored(g, q) for q in QUESTIONS) for g in graphs])
unknown_rules = np.array([sum(not is_stored(g, q) and not ruled_out(g, q) for q in QUESTIONS)
                          for g in graphs])
graph = graphs[STORED]
found = match(graph, PATTERN)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.45, 1], layout="constrained")
for fact in TRUE_FACTS:
    s, p, o = fact
    here, hit = fact in graph, fact in found
    style = dict(arrowstyle="-|>", color=COLOR[p] if here else "0.6", lw=2.6 if hit else 1.2,
                 ls="-" if here else ":", alpha=1 if hit or not here else 0.45, shrinkA=13, shrinkB=13)
    left.annotate("", PLACE[o], PLACE[s], arrowprops=style)
for name, xy in PLACE.items():
    asked = name in PATTERN
    left.text(*xy, name, ha="center", va="center", fontsize=9, color="w" if asked else "k",
              bbox=dict(boxstyle="round", fc="C0" if asked else "white", ec="0.5", alpha=0.95))
for p, color in COLOR.items():
    left.plot([], [], color=color, label=p)
left.plot([], [], color="0.6", ls=":", label="true, not stored")
left.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3, fontsize=8)
left.set(title=f"{STORED} of {len(TRUE_FACTS)} facts stored, thick = fits the pattern",
         xlim=(-.05, 1.05), ylim=(0, 1.04))
left.axis("off")

right.plot(100 * unknown / n, label='open world: "unknown"')
if TWO_RULES:
    right.plot(100 * unknown_rules / n, color="C2", label='open world + two rules: "unknown"')
right.plot(100 * closed_wrong / n, color="C7", label="closed world: wrong answer")
right.axvline(STORED, color="k", ls=":", lw=1)
right.set(title="price of each reading", xlabel="facts stored", ylabel=f"% of {n} questions", ylim=(0, 102))
right.legend(fontsize=8)

print(f"pattern {PATTERN} fits {len(found)} stored triples, {len(match(truth, PATTERN))} in the real world:")
for t in sorted(found):
    print("   ", " - ".join(t))
print(f"closed world wrong    {closed_wrong[STORED]} of {n} ({closed_wrong[STORED] / n:.1%})")
print(f"open world unknown    {unknown[STORED]} of {n} ({unknown[STORED] / n:.1%})")
print(f"  with the two rules  {unknown_rules[STORED]} of {n}; "
      f"with all facts stored {unknown_rules[-1]} of {n}")
plt.show()
