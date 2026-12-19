"""Property graphs vs RDF: where do the notes on an edge go?

Writes the two marriages of Elizabeth Taylor and Richard Burton in five RDF encodings,
counts the triples, and checks whether the dates of each marriage can still be recovered.
"""
import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---------------------------------------
ENCODING = "RDF 1.2"     # plain, reification, marriage node, RDF-star, RDF 1.2
NOTES = 3                # notes per marriage, 0 to 4: from, to, place, ended_by
MARRIAGES = 2            # 1 or 2

# the property graph: every edge has its own identity and its own key-value pairs
EDGES = [{"from": 1964, "to": 1974, "place": "Montreal", "ended_by": "divorce"},
         {"from": 1975, "to": 1976, "place": "Botswana", "ended_by": "divorce"}]
ENCODINGS = ["plain", "reification", "marriage node", "RDF-star", "RDF 1.2"]
FACT = (":Taylor", ":marriedTo", ":Burton")


def to_rdf(encoding, marriages, notes):
    """The same edges as a SET of triples, so anything said twice is kept once."""
    triples = set() if encoding == "marriage node" else {FACT}
    for i, edge in enumerate(EDGES[:marriages], 1):
        name = f":m{i}"                              # the node that stands for this marriage
        if encoding == "plain":
            continue                                 # no node, so no place for notes
        if encoding == "reification":                # describe the sentence part by part
            triples |= {(name, "a", "rdf:Statement"), (name, "rdf:subject", FACT[0]),
                        (name, "rdf:predicate", FACT[1]), (name, "rdf:object", FACT[2])}
        elif encoding == "marriage node":            # an event with two partners
            triples |= {(name, "a", ":Marriage"), (name, ":partner", FACT[0]), (name, ":partner", FACT[2])}
        elif encoding == "RDF-star":                 # the triple itself is the subject
            name = FACT
        elif encoding == "RDF 1.2":                  # a named reifier points to the triple
            triples.add((name, "rdf:reifies", FACT))
        triples |= {(name, ":" + key, value) for key, value in list(edge.items())[:notes]}
    return triples


def begin_and_end(triples):
    """The query  ?x :from ?a . ?x :to ?b  : join two patterns on the shared variable ?x."""
    return sorted((a, b) for x, p, a in triples if p == ":from"
                  for y, q, b in triples if q == ":to" and y == x)


# --- compute ------------------------------------------------------------
truth = {(e["from"], e["to"]) for e in EDGES[:MARRIAGES]}
sets = {enc: to_rdf(enc, MARRIAGES, NOTES) for enc in ENCODINGS}
pairs = {enc: begin_and_end(t) for enc, t in sets.items()}

# --- draw ---------------------------------------------------------------
fig, (top, left, right) = plt.subplots(3, 1, figsize=(9, 8.6), height_ratios=[2.1, 1, 1],
                                       layout="constrained")
graph = sets[ENCODING]
nodes = {x for s, _, o in graph for x in (s, o)}
place = {FACT[0]: (0, .5), FACT[2]: (1, .5), FACT: (.5, .5), ":m1": (.5, .76), ":m2": (.5, .24)}
for row, marriage in [(1, ":m1"), (0, ":m2"), (1, FACT)]:    # spread the remaining nodes over two rows
    rest = [x for s, _, x in sorted(graph, key=str) if s == marriage and x not in place]
    halves = [(rest, row)] if marriage != FACT else [(rest[::2], 1), (rest[1::2], 0)]
    for part, r in halves:
        for j, x in enumerate(part):
            place[(marriage, x)] = ((j + 1) / (len(part) + 1), r)
for s, p, o in graph:
    a, b = place[s], place.get((s, o), place.get(o))
    color = "C1" if (s, p, o) == FACT else "C6" if p[1:] in EDGES[0] else "C2"
    top.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4 if color == "C1" else 1.2,
                                           shrinkA=12, shrinkB=11))
    t = .55 if color != "C1" else .25
    top.text(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), p, ha="center", va="center",
             fontsize=7.5, color="0.3", bbox=dict(fc="w", ec="none", pad=.5, alpha=.8))
    for x, xy in [(s, a), (o, b)]:
        top.text(*xy, "the triple" if x == FACT else x, ha="center", va="center", fontsize=9, zorder=5,
                 bbox=dict(boxstyle="round", fc="w", ec=color if x not in place else "k"))
top.set(title=f"{ENCODING}: {len(graph)} triples", xlim=(-.08, 1.08), ylim=(-.1, 1.1))
top.axis("off")

colors = ["C1" if e == ENCODING else "C0" for e in ENCODINGS]
bars = left.bar(ENCODINGS, [len(t) for t in sets.values()], color=colors)
left.bar_label(bars)
left.set(title=f"triples for {MARRIAGES} marriage(s) with {NOTES} notes each", ylabel="triples")
left.margins(y=.18)
good = [sum(p in truth for p in pairs[e]) for e in ENCODINGS]
wrong = [len(pairs[e]) - g for e, g in zip(ENCODINGS, good)]
right.bar(ENCODINGS, good, color="C2", label="right (begin, end) pairs")
right.bar(ENCODINGS, wrong, bottom=good, color="C7", label="wrong pairs")
right.set(title='answers to "when did each marriage begin and end?"', ylabel="rows returned", ylim=(0, 4.6))
right.legend(loc="upper left")

print(f"property graph    {MARRIAGES} edges, {MARRIAGES * NOTES} properties")
for e in ENCODINGS:
    print(f"{e:<17} {len(sets[e]):>2} triples, pairs: {pairs[e] or 'none'}")
plt.show()
