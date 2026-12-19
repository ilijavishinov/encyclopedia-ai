"""Text-to-Cypher, SPARQL and SQL: answering by writing queries.

Runs the graph patterns of the page on a small restaurant graph, with one typical mistake of your
choice, and simulates how far checks and retries can raise the share of right queries.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "suppliers"   # restaurants, stars, suppliers, organic, count
MISTAKE = "none"         # none, name (invented link), direction, value, missing (a condition)
P_MISTAKE = 0.06         # chance of a mistake per element of the query
RETRIES = 2              # new attempts after a detected mistake
SEED = 0

CHEFS = {"Moreno": "Lantern", "Adler": "Tidepool", "Tran": "Quill", "Wolfe": "Ember", "Ito": "Nettle"}
STARS = {"Lantern": 1, "Tidepool": 2, "Quill": 3, "Ember": 2, "Nettle": 1}
ORGANIC = {"Hillfarm": True, "Bluefish": False, "Greenleaf": True, "Oldmill": False}
CITY = {"Lantern": "Pellmar", "Tidepool": "Pellmar", "Quill": "Saro", "Ember": "Kestrel", "Nettle": "Pellmar",
        "Hillfarm": "Pellmar", "Bluefish": "Saro", "Greenleaf": "Kestrel", "Oldmill": "Pellmar"}
BUYS = {"Lantern": ["Hillfarm", "Bluefish"], "Tidepool": ["Bluefish"], "Quill": ["Bluefish", "Greenleaf"],
        "Ember": ["Oldmill", "Greenleaf"], "Nettle": ["Oldmill"]}

NODES = {n: ("Chef", {"name": n}) for n in CHEFS}
NODES |= {n: ("Restaurant", {"name": n, "stars": s}) for n, s in STARS.items()}
NODES |= {n: ("Supplier", {"name": n, "organic": o}) for n, o in ORGANIC.items()}
NODES |= {n: ("City", {"name": n}) for n in ("Pellmar", "Saro", "Kestrel")}
LINKS = [(a, "WORKS_AT", b) for a, b in CHEFS.items()] + [(a, "IN", b) for a, b in CITY.items()]
LINKS += [(a, "BUYS_FROM", b) for a, bs in BUYS.items() for b in bs]
KIND = {"c": "City", "r": "Restaurant", "s": "Supplier", "h": "Chef"}

in_pellmar, works_at, buys = ("r", "IN", "c"), ("h", "WORKS_AT", "r"), ("r", "BUYS_FROM", "s")
# a filter: variable, property, test, value, value as a careless LLM would write it
pellmar = ("c", "name", "=", "Pellmar", "City of Pellmar")
two_stars, organic = ("r", "stars", ">=", 2, "two"), ("s", "organic", "=", True, "yes")
QUESTIONS = {          # text, links, filter, what to return
    "restaurants": ("Which restaurants are in Pellmar?", [in_pellmar], pellmar, "r"),
    "stars": ("Which chefs work at a restaurant with two or more stars?", [works_at], two_stars, "h"),
    "suppliers": ("Who supplies the restaurants in Pellmar?", [in_pellmar, buys], pellmar, "s"),
    "organic": ("Which chefs cook with organic supplies?", [buys, works_at], organic, "h"),
    "count": ("How many restaurants in Pellmar buy from a supplier in the same city?",
              [in_pellmar, buys, ("s", "IN", "c")], pellmar, "r"),
}


def spoil(links, test, mistake):
    """Build one typical error of a language model into a correct query."""
    links = list(links)
    if mistake == "name":
        links[0] = (links[0][0], links[0][1] + "_OF", links[0][2])
    if mistake == "direction":
        i = next(i for i, link in enumerate(links) if link[1] != "BUYS_FROM")
        links[i] = links[i][::-1]
    if mistake == "value":
        test = (*test[:3], test[4])
    if mistake == "missing":
        links, test = (links[:-1], test) if len(links) == 3 else (links, None)
    return links, test


def run(links, test):
    """Pattern matching: extend the partial matches link by link. Returns the matches after every step."""
    def fits(var, node):
        kind, props = NODES[node]
        if kind != KIND[var]:
            return False
        if test is None or test[0] != var:
            return True
        x, wanted = props[test[1]], test[3]
        return x == wanted if test[2] == "=" else isinstance(wanted, int) and x >= wanted

    steps = [[{}]]
    for a, relation, b in links:
        steps.append([{**m, a: x, b: y} for m in steps[-1] for x, r, y in LINKS
                      if r == relation and fits(a, x) and fits(b, y) and m.get(a, x) == x and m.get(b, y) == y])
    return steps


def cypher(links, test, returned, count):
    pattern = ",\n      ".join(f"({a}:{KIND[a]})-[:{r}]->({b}:{KIND[b]})" for a, r, b in links)
    where = f"\nWHERE {test[0]}.{test[1]} {test[2]} {test[3]!r}" if test else ""
    result = f"count(DISTINCT {returned})" if count else f"DISTINCT {returned}.name"
    return f"MATCH {pattern}{where}\nRETURN {result}"


text, links, test, returned = QUESTIONS[QUESTION]
answers = []
for mistake in ("none", MISTAKE):
    query = spoil(links, test, mistake)
    steps = run(*query)
    found = sorted({m[returned] for m in steps[-1]})
    answers.append(str(len(found)) if QUESTION == "count" else ", ".join(found) or "0 rows")

# --- checks and retries: a = right, D = wrong and noticed, u = wrong and unnoticed ---
links_in_query = np.arange(1, 7)
elements = 2 * links_in_query + 1
NOTICED = {"no checks": 0.0, "+ check names and directions": 0.5, "+ react to empty results": 0.7}
curves = {}
for label, seen in NOTICED.items():
    a = (1 - P_MISTAKE) ** elements
    u = (1 - P_MISTAKE * seen) ** elements - a        # only mistakes that no check can see
    D = 1 - a - u
    curves[label] = a * sum(D**i for i in range(RETRIES + 1))
ceiling = a / np.maximum(a + u, 1e-12)

rng = np.random.default_rng(SEED)                     # the same by simulation, with all checks
right = np.zeros(6)
for i, m in enumerate(elements):
    wrong = rng.random((20000, RETRIES + 1, m)) < P_MISTAKE
    noticed = (wrong & (rng.random(wrong.shape) < 0.7)).any(-1)
    accepted = np.where(noticed.all(1), RETRIES, (~noticed).argmax(1))      # first attempt that passes the checks
    right[i] = (~wrong.any(-1))[np.arange(20000), accepted].mean()

# --- draw ---------------------------------------------------------------
fig, (left, mid) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", width_ratios=[1.3, 1])
rows = {"Chef": (3, "C2"), "Restaurant": (2, "C0"), "Supplier": (1, "C3"), "City": (0, "C6")}
at = {}
for kind, (y, _) in rows.items():
    names = [n for n in NODES if NODES[n][0] == kind]
    at |= {n: ((i + 0.5) / len(names) * 5, y) for i, n in enumerate(names)}
used = {(m[a], r, m[b]) for m in steps[-1] for a, r, b in query[0]}
for a, r, b in LINKS:
    hit = (a, r, b) in used
    left.annotate("", at[b], at[a], arrowprops=dict(
        arrowstyle="->", color="C1" if hit else "0.75", lw=2.5 if hit else 1, shrinkA=9, shrinkB=9))
for n, (x, y) in at.items():
    left.plot(x, y, "o", ms=13, color=rows[NODES[n][0]][1], mec="k" if n in found else "none", mew=2.5)
    left.annotate(n, (x, y), xytext=(0, 11), textcoords="offset points", ha="center",
                  bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.5))
left.set(title=f"{text}\nresult: {answers[1]}", xlim=(0, 5), ylim=(-0.4, 3.5))
left.axis("off")
for (label, curve), color in zip(curves.items(), ["C3", "C0", "C2"]):
    mid.plot(links_in_query, curve, "o-", color=color, label=label)
mid.plot(links_in_query, right, "kx", label="the last one, simulated")
mid.plot(links_in_query, ceiling, "k--", lw=1.2, label="ceiling: unlimited retries")
mid.set(title=f"{P_MISTAKE:.0%} mistakes per element, {RETRIES} retries", xlabel="links in the query",
        ylabel="right queries", ylim=(0, 1.04))
mid.legend(loc="lower left")

print(text)
print(cypher(*query, returned, QUESTION == "count"))
print("partial matches after every link:", " -> ".join(str(len(s)) for s in steps[1:]))
print("result:      ", answers[1])
print("right answer:", answers[0])
print("right queries with 3 links: " + ", ".join(f"{c[2]:.0%} {label}" for label, c in curves.items())
      + f"; ceiling {ceiling[2]:.0%}")
plt.show()
