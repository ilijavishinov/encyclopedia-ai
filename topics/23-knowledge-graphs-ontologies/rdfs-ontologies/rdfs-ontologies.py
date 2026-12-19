"""Ontologies & RDFS: adding the facts that nobody wrote down.

A few facts, a small schema and four kinds of rule. The rules are applied in rounds until
nothing new appears, and every new triple remembers why it was added.
"""
from collections import Counter

import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "Agent"                       # list the members of this class
SLOPPY_FACT = False                      # add "North Press wrote Catalogue"?
USE = {"subclass", "domain", "range", "subproperty"}  # remove a rule to see what it did

SUBCLASS = {"Person": "Agent", "Organisation": "Agent", "Author": "Person", "Student": "Person",
            "University": "Organisation", "Publisher": "Organisation", "Book": "Work", "Article": "Work"}
DOMAIN = {"wrote": "Author", "studiesAt": "Student", "publishedBy": "Book"}
RANGE = {"wrote": "Work", "studiesAt": "University", "publishedBy": "Publisher", "contributedTo": "Work"}
SUBPROPERTY = {"wrote": "contributedTo"}
FACTS = [("Ana", "wrote", "Graph Atlas"), ("Graph Atlas", "publishedBy", "North Press"),
         ("Ben", "studiesAt", "Coimbra"), ("Ben", "wrote", "Paper 7"), ("Paper 7", "type", "Article")]


def conclusions(triple):
    """Everything that follows from ONE triple and the schema in one step."""
    s, p, o = triple
    if p == "type":
        if "subclass" in USE and o in SUBCLASS:
            yield (s, "type", SUBCLASS[o]), "subclass"
        return
    if "domain" in USE and p in DOMAIN:
        yield (s, "type", DOMAIN[p]), "domain"       # a conclusion, not a check!
    if "range" in USE and p in RANGE:
        yield (o, "type", RANGE[p]), "range"
    if "subproperty" in USE and p in SUBPROPERTY:
        yield (s, SUBPROPERTY[p], o), "subproperty"


def materialise(facts):
    """Forward chaining to the fixpoint. Returns {triple: (round, rule, reason)}."""
    known = {t: (0, "stated", None) for t in facts}
    for r in range(1, 100):
        new = {}
        for triple in known:
            for conclusion, rule in conclusions(triple):
                if conclusion not in known:
                    new.setdefault(conclusion, (r, rule, triple))
        if not new:
            return known
        known |= new


def explain(triple):
    """Follow the reasons back to a stated fact."""
    _, rule, reason = known[triple]
    return " ".join(triple) + (f"  <- {rule} of: {explain(reason)}" if reason else "  (stated)")


# --- compute ------------------------------------------------------------
facts = FACTS + ([("North Press", "wrote", "Catalogue")] if SLOPPY_FACT else [])
known = materialise(facts)
rounds = max(r for r, _, _ in known.values())
members = [s for s, p, o in known if p == "type" and o == QUESTION]
individuals = list(dict.fromkeys(x for s, p, o in facts for x in (s, o) if x not in SUBCLASS))
classes = ["Agent", "Person", "Author", "Student", "Organisation", "University", "Publisher",
           "Work", "Book", "Article"]

# --- draw ---------------------------------------------------------------
COLOR = {"stated": "0.35", "subclass": "C0", "domain": "C1", "range": "C2", "subproperty": "C4"}
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4), width_ratios=[1.6, 1], layout="constrained")
for (s, p, o), (r, rule, _) in known.items():
    if p == "type":
        y, x = individuals.index(s), classes.index(o)
        left.scatter(x, y, s=420, color=COLOR[rule])
        left.text(x, y, r, color="w", ha="center", va="center", weight="bold")
left.axvspan(classes.index(QUESTION) - 0.5, classes.index(QUESTION) + 0.5, color="C6", alpha=0.12)
left.set(title="who is a member of what (number = round in which it was derived)", xticks=range(len(classes)),
         yticks=range(len(individuals)), yticklabels=individuals, xlim=(-.5, len(classes) - .5),
         ylim=(len(individuals) - .5, -.5))
left.set_xticklabels(classes, rotation=35, ha="right")

bottom = [0] * (rounds + 1)
for rule, color in COLOR.items():
    size = [sum(v[0] <= r and v[1] == rule for v in known.values()) for r in range(rounds + 1)]
    right.bar(range(rounds + 1), size, bottom=bottom, color=color, label=rule)
    bottom = [a + b for a, b in zip(bottom, size)]
right.bar_label(right.containers[-1], labels=bottom)
right.set(title="size of the graph", xlabel="round", ylabel="triples", xticks=range(rounds + 1),
          ylim=(0, 1.35 * max(bottom)))
right.legend(ncols=2, loc="upper left", fontsize=8)

print(f"facts stated {len(facts)}, after {rounds} rounds {len(known)}")
print("added by:", dict(Counter(rule for _, rule, _ in known.values() if rule != "stated")))
print(f"members of {QUESTION}: {', '.join(members) or 'none'}")
for m in members:
    print("  ", explain((m, "type", QUESTION)))
plt.show()
