"""SHACL: validating graph data with shapes.

Seven books with planted mistakes are checked against the same rules in three
ways: as SHACL shapes, as shapes after type inference, and as OWL axioms.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MIN_AUTHORS = 1
MAX_AUTHORS = 3
MAX_PUBLISHERS = 1
AUTHORS_ARE_PERSONS = True
YEAR_IS_INTEGER = True
ALLOW_ANONYMOUS = False   # sh:or: an anonymous book needs no author

# the data graph as triples (subject, property, object)
TRIPLES = [
    ("Dune", "author", "Frank Herbert"), ("Dune", "publisher", "Chilton"), ("Dune", "year", 1965),
    ("Emma", "publisher", "John Murray"), ("Emma", "year", 1815),                          # author is missing
    ("Beowulf", "publisher", "Norton"), ("Beowulf", "year", 2000), ("Beowulf", "anonymous", True),
    ("Ulysses", "author", "Dublin"), ("Ulysses", "publisher", "Shakespeare & Co."), ("Ulysses", "year", 1922),
    ("Hamlet", "author", "W. Shakespeare"), ("Hamlet", "publisher", "Penguin"), ("Hamlet", "year", "c. 1600"),
    ("Walden", "author", "H. D. Thoreau"), ("Walden", "publisher", "Ticknor & Fields"),
    ("Walden", "publisher", "Ticknor and Fields"), ("Walden", "year", 1854),
    ("Good Omens", "author", "Terry Pratchett"), ("Good Omens", "author", "Neil Gaiman"),
    ("Good Omens", "publisher", "Gollancz"), ("Good Omens", "year", 1990),
    # types: nobody recorded one for Frank Herbert
    ("Dublin", "type", "City"), ("W. Shakespeare", "type", "Person"), ("H. D. Thoreau", "type", "Person"),
    ("Terry Pratchett", "type", "Person"), ("Neil Gaiman", "type", "Person"),
]
BOOKS = ["Dune", "Emma", "Beowulf", "Ulysses", "Hamlet", "Walden", "Good Omens"]
CHECKS = ["author count", "author type", "year", "publisher"]
REAL_ERRORS = {("Emma", "author count"), ("Ulysses", "author type"),
               ("Hamlet", "year"), ("Walden", "publisher")}
OK, INFERRED, VIOLATION, CONTRADICTION = range(4)


def values(graph, subject, prop):
    """Follow one property from one node: the value nodes of a shape."""
    return [o for s, p, o in graph if s == subject and p == prop]


def infer_types(graph):
    """RDFS range rule: whatever stands in the author position is a Person."""
    return graph + [(o, "type", "Person") for s, p, o in graph if p == "author"]


def validate(graph):
    """SHACL: count and test what is written in the graph. Anything not there does not exist."""
    report = {}
    for book in BOOKS:
        authors = values(graph, book, "author")
        excused = ALLOW_ANONYMOUS and True in values(graph, book, "anonymous")
        fails = {
            "author count": len(authors) > MAX_AUTHORS or (len(authors) < MIN_AUTHORS and not excused),
            "author type": AUTHORS_ARE_PERSONS
            and any("Person" not in values(graph, a, "type") for a in authors),
            "year": YEAR_IS_INTEGER and any(not isinstance(y, int) for y in values(graph, book, "year")),
            "publisher": len(values(graph, book, "publisher")) > MAX_PUBLISHERS,
        }
        report[book] = [VIOLATION if fails[c] else OK for c in CHECKS]
    return report


def reason(graph):
    """OWL: the same sentences become sources of new facts. Only an impossibility is an error."""
    report = {}
    for book, row in validate(graph).items():
        # missing author -> an unknown one exists; too many -> they are the same; wrong type -> one more type.
        # A text can never be an integer, so the year is a genuine contradiction.
        report[book] = [OK if s == OK else CONTRADICTION if c == "year" else INFERRED
                        for c, s in zip(CHECKS, row)]
    return report


# --- compute ------------------------------------------------------------
# With inference switched on, the enlarged graph is validated by exactly the same code.
typed = infer_types(TRIPLES) if AUTHORS_ARE_PERSONS else TRIPLES
readings = {"SHACL on the graph as it is": validate(TRIPLES),
            "infer types first, then SHACL": validate(typed),
            "OWL reading of the same rules": reason(TRIPLES)}

# --- draw ---------------------------------------------------------------
COLORS = np.array([[225, 245, 240], [190, 217, 248], [246, 190, 190], [236, 70, 71]]) / 255
SYMBOL = {OK: "ok", INFERRED: "infer", VIOLATION: "violation", CONTRADICTION: "clash"}
fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True, layout="constrained")
for ax, (name, report) in zip(axes, readings.items()):
    grid = np.array([report[b] for b in BOOKS])
    ax.imshow(COLORS[grid], aspect="auto")
    for i, j in np.ndindex(grid.shape):
        ax.text(j, i, SYMBOL[grid[i, j]], ha="center", va="center", fontsize=8)
        if (BOOKS[i], CHECKS[j]) in REAL_ERRORS:          # frame the mistakes that were planted
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec="k", lw=1.6))
    ax.set(title=name, xticks=range(4), yticks=range(len(BOOKS)))
    ax.set_xticklabels(CHECKS, rotation=20)
    ax.set_yticklabels(BOOKS)
    ax.grid(False)
fig.supxlabel("black frame = a real mistake in the data", fontsize=9)

print(f"{'reading':<32}{'complaints':>11}{'real errors':>13}{'false alarms':>14}{'inferred':>10}")
for name, report in readings.items():
    cells = {(b, c): s for b in BOOKS for c, s in zip(CHECKS, report[b])}
    flagged = {k for k, s in cells.items() if s in (VIOLATION, CONTRADICTION)}
    print(f"{name:<32}{len(flagged):>11}{len(flagged & REAL_ERRORS):>10}/4{len(flagged - REAL_ERRORS):>14}"
          f"{sum(s == INFERRED for s in cells.values()):>10}")
plt.show()
