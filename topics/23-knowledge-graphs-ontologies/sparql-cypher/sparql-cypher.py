"""Querying graphs: SPARQL & Cypher.

A graph query engine in a few lines: match one pattern, then join the next one. Shows how
the matching rules change the answer and how the order of the patterns changes the work.
"""
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUERY = "same taste"     # any key of QUERIES, or add your own
RULES = "sparql"         # sparql: overlap allowed, cypher: no edge used twice, node: no node used twice
SEED = 2                 # the simulated town
TOWN_SIZE = 120

QUERIES = {              # one triple pattern per item; ?name is a variable, knows+ = one or more steps
    "same taste": ["?a likes ?h", "?b likes ?h", "?a livesIn ?c", "?b livesIn ?c"],
    "portugal": ["?x livesIn ?c", "?c in Portugal"],
    "friends of friends": ["Ana knows ?b", "?b knows ?c"],
    "triangles": ["?a knows ?b", "?b knows ?c", "?c knows ?a"],
    "reach": ["Ana knows+ ?x"],
}
SMALL = [tuple(line.split()) for line in """
    Ana knows Ben; Ben knows Chloe; Chloe knows Ana; Ben knows Dan; Dan knows Eva;
    Chloe knows Eva; Eva knows Finn; Ana livesIn Lisbon; Ben livesIn Lisbon; Chloe livesIn Oslo;
    Eva livesIn Oslo; Dan livesIn Porto; Finn livesIn Porto; Lisbon in Portugal; Porto in Portugal;
    Oslo in Norway; Ana likes jazz; Ben likes jazz; Ben likes chess;
    Chloe likes jazz; Dan likes chess; Eva likes jazz; Finn likes chess""".replace("\n", " ").split(";")]


def make_town(rng):
    """Everyone knows 4 random people, lives in one of 12 cities and likes 2 of 12 things."""
    people = ["Ana", "Ben"] + [f"p{i}" for i in range(2, TOWN_SIZE)]
    graph = [(f"city{c}", "in", "Portugal" if c % 6 == 0 else f"land{c % 6}") for c in range(12)]
    for i, name in enumerate(people):
        others = [p for p in people if p != name]
        graph += [(name, "knows", p) for p in rng.choice(others, 4, replace=False)]
        graph += [(name, "livesIn", f"city{rng.integers(12)}")]
        graph += [(name, "likes", f"thing{t}") for t in rng.choice(12, 2, replace=False)]
    return graph


def routes(edges, start, rules, used=(), visited=None):
    """All ways to walk from start along the given edges (or, for SPARQL, each end point once)."""
    if rules == "sparql":
        seen, frontier = {}, [start]
        while frontier:
            x = frontier.pop(0)
            for i, (a, b) in edges.items():
                if a == x and b not in seen:
                    seen[b] = ()
                    frontier.append(b)
        return list(seen.items())
    out, visited = [], visited or [start]
    for i, (a, b) in edges.items():
        if a == start and i not in used and not (rules == "node" and b in visited):
            out += [(b, used + (i,))] + routes(edges, b, rules, used + (i,), visited + [b])
    return out


def extend(graph, rows, pattern, rules):
    """Join: combine every partial answer with every triple that fits and does not contradict it."""
    s, p, o = pattern.split()
    edges = {i: (a, b) for i, (a, rel, b) in enumerate(graph) if rel == p.rstrip("+")}
    if p.endswith("+"):
        starts = {a for a, _ in edges.values()}
        candidates = [(a, b, used) for a in starts for b, used in routes(edges, a, rules)]
    else:
        candidates = [(a, b, (i,)) for i, (a, b) in edges.items()]
    by_start = {}
    for a, b, used in candidates:
        by_start.setdefault(a, []).append((a, b, used))
    result = []
    for binding, used_before in rows:
        known = binding.get(s) if s[0] == "?" else s
        for a, b, used in (candidates if known is None else by_start.get(known, [])):
            new = dict(binding)
            fits = all(new.setdefault(x, v) == v if x[0] == "?" else x == v for x, v in [(s, a), (o, b)])
            if fits and rules == "cypher" and set(used) & set(used_before):
                fits = False                          # Cypher: an edge may be used only once
            named = [x for x in (s, o) if x[0] != "?"]
            if fits and rules == "node" and len({*new.values(), *named}) < len(new) + len(named):
                fits = False                          # strictest: all things in the picture are different
            if fits:
                result.append((new, used_before + used))
    return result


def run(graph, patterns, rules):
    """Returns the answers and the number of rows after every pattern."""
    rows, sizes = [({}, ())], []
    for pattern in patterns:
        rows = extend(graph, rows, pattern, rules)
        sizes.append(len(rows))
    return rows, sizes


def connected(order):
    """Skip orders that would join two patterns without a common variable."""
    names = [{w for w in p.split() if w[0] == "?"} for p in order]
    return all(names[i] & set().union(*names[:i]) for i in range(1, len(names)))


# --- compute ------------------------------------------------------------
patterns = QUERIES[QUERY]
town = make_town(np.random.default_rng(SEED))
counts = {r: len(run(SMALL, patterns, r)[0]) for r in ("sparql", "cypher", "node")}
answers = run(SMALL, patterns, RULES)[0]
orders = {}
if not any("+" in p for p in patterns):
    orders = {o: run(town, o, RULES)[1] for o in permutations(patterns) if connected(o)}

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8), width_ratios=[1, 1.6], layout="constrained")
bars = left.bar(["SPARQL", "Cypher", "no node twice"], counts.values(), color=["C0", "C1", "C2"])
left.bar_label(bars)
left.set(title=f'"{QUERY}" on the small graph', ylabel="answer rows")
if orders:
    best, worst = min(orders, key=lambda o: sum(orders[o])), max(orders, key=lambda o: sum(orders[o]))
    steps = range(1, len(patterns) + 1)
    for o, sizes in orders.items():
        right.semilogy(steps, sizes, color="0.6", lw=0.8)
    right.semilogy(steps, orders[worst], "o-", color="C7", label="worst order")
    right.semilogy(steps, orders[tuple(patterns)], "o--", color="C3", label="as written")
    right.semilogy(steps, orders[best], "o-", color="C2", label="best order")
    right.set(title=f"town of {TOWN_SIZE}: size of the partial result", xlabel="patterns joined",
              ylabel="rows held", xticks=steps)
else:                                                 # a path query: routes against people
    lengths, frontier, reached, total, n_routes, n_people = range(1, 6), [("Ana", ())], set(), 0, [], []
    friends = {}
    for i, (a, rel, b) in enumerate(town):
        if rel == "knows":
            friends.setdefault(a, []).append((i, b))
    for _ in lengths:
        frontier = [(b, used + (i,)) for x, used in frontier for i, b in friends[x] if i not in used]
        total, reached = total + len(frontier), reached | {b for b, _ in frontier}
        n_routes, n_people = n_routes + [total], n_people + [len(reached)]
    right.semilogy(lengths, n_routes, "o-", color="C7", label="one row per route (Cypher *)")
    right.semilogy(lengths, n_people, "o-", color="C0", label="each person once (SPARQL +)")
    right.set(title=f"town of {TOWN_SIZE}: everyone Ana can reach", xlabel="steps allowed", ylabel="rows",
              xticks=lengths)
right.legend()

print("query:", " . ".join(patterns))
print("rows on the small graph:", counts)
for binding, _ in answers[:6]:
    print("   ", binding)
if orders:
    print(f"town, rows handled: as written {sum(orders[tuple(patterns)])}, best {sum(orders[best])}, "
          f"worst {sum(orders[worst])}")
    print("best order:", " . ".join(best))
else:
    print(f"town, up to 5 steps: {n_routes[-1]} routes to {n_people[-1]} people")
plt.show()
