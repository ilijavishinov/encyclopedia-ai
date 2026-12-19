"""Rules & Datalog: forward and backward reasoning.

A small Datalog engine: naive and semi-naive forward evaluation with "not", and a backward
evaluation that answers one question by filling a table per sub-question.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROGRAM = "left"        # left, right, doubling, same generation, unreachable
GRAPH = "chain"         # chain, cycle, tree, random
NODES = 10
SEED = 3                # only for the random graph

PROGRAMS = {            # capital letters are variables
    "left": "path(X,Y) :- edge(X,Y). path(X,Y) :- path(X,Z), edge(Z,Y).",
    "right": "path(X,Y) :- edge(X,Y). path(X,Y) :- edge(X,Z), path(Z,Y).",
    "doubling": "path(X,Y) :- edge(X,Y). path(X,Y) :- path(X,Z), path(Z,Y).",
    "same generation": "same(X,Y) :- edge(P,X), edge(P,Y). same(X,Y) :- edge(P,X), same(P,Q), edge(Q,Y).",
    "unreachable": "path(X,Y) :- edge(X,Y). path(X,Y) :- path(X,Z), edge(Z,Y). "
                   "cut(X,Y) :- node(X), node(Y), not path(X,Y).",
}


def make_edges(rng):
    pairs = {"chain": [(i - 1, i) for i in range(2, NODES + 1)],
             "tree": [(i // 2, i) for i in range(2, NODES + 1)]}
    pairs["cycle"] = pairs["chain"] + [(NODES, 1)]
    if GRAPH != "random":
        return pairs[GRAPH]
    edges = {(1, int(rng.integers(2, NODES + 1)))}
    while len(edges) < round(1.3 * NODES):
        a, b = rng.integers(1, NODES + 1, 2).tolist()
        if a != b:
            edges.add((a, b))
    return sorted(edges)


def parse(text):
    """Each rule becomes (head, body); an atom is (name, arguments, is_negated)."""
    rules = []
    for line in filter(str.strip, text.split(".")):
        found = re.findall(r"(not )?(\w+)\(([^)]*)\)", line)
        atoms = [(name, tuple(args.split(",")), bool(no)) for no, name, args in found]
        rules.append((atoms[0], sorted(atoms[1:], key=lambda a: a[2])))     # "not" is tested last
    return rules


def layers(rules):
    """A relation stands above everything it negates (stratification)."""
    level = {head[0]: 0 for head, _ in rules}
    for _ in range(len(rules) + 1):
        for head, body in rules:
            level[head[0]] = max([level[head[0]]] + [level[a[0]] + a[2] for a in body if a[0] in level])
    if max(level.values()) >= len(level):
        raise ValueError('"not" inside its own loop: no order of layers exists')
    return level


def match(args, row, env):
    """Fill variables so that the arguments equal the row; None if that is impossible."""
    env = dict(env)
    for a, value in zip(args, row):
        if env.setdefault(a, value) != value if a[0].isupper() else a != str(value):
            return None
    return env


def fillings(body, facts_for, i=0, env={}):
    """All ways to make the whole rule body true."""
    if i == len(body):
        yield env
        return
    name, args, negated = body[i]
    matches = [e for row in facts_for(i, name) if (e := match(args, row, env)) is not None]
    if negated:
        matches = [] if matches else [env]
    for e in matches:
        yield from fillings(body, facts_for, i + 1, e)


def forward(rules, base, semi_naive):
    """Returns all facts, the round in which each was found, and the rule firings per round."""
    facts, level = {**base, **{head[0]: set() for head, _ in rules}}, layers(rules)
    found_in, firings = {}, []
    for layer in range(max(level.values()) + 1):
        here = [(h, b) for h, b in rules if level[h[0]] == layer]
        old, delta = None, None                        # facts before the last round, and its news
        while True:
            fired = []
            for head, body in here:
                recursive = [j for j, a in enumerate(body) if level.get(a[0]) == layer and not a[2]]
                if not semi_naive or old is None:
                    plans = [lambda i, name: facts[name]]
                else:                                  # position j must use last round's news
                    plans = [lambda i, name, j=j: delta[name] if i == j else
                             old[name] if i in recursive and i > j else facts[name] for j in recursive]
                for plan in plans:
                    fired += [(head[0], tuple(env[a] for a in head[1])) for env in fillings(body, plan)]
            firings.append(len(fired))
            news = {f for f in fired if f[1] not in facts[f[0]]}
            old = {name: set(rows) for name, rows in facts.items()}
            delta = {name: {row for n, row in news if n == name} for name in facts}
            for name, row in news:
                facts[name].add(row)
                found_in[name, row] = len(firings)
            if not news:
                break
    return facts, found_in, firings


def backward(rules, base, goal):
    """Tabling: goal is (name, pattern) with None for unknown. Every sub-question gets a table."""
    tables, changed = {goal: set()}, True
    while changed:
        changed = False
        for (name, pattern), rows in list(tables.items()):
            for head, body in rules:
                if head[0] != name:
                    continue
                stack = [(0, {a: v for a, v in zip(head[1], pattern) if v is not None})]
                while stack:
                    i, env = stack.pop()
                    if i == len(body):
                        row = tuple(env[a] for a in head[1])
                        changed |= row not in rows
                        rows.add(row)
                        continue
                    sub, args, _ = body[i]
                    if sub not in base:                # ask a smaller question
                        question = (sub, tuple(env.get(a) for a in args))
                        changed |= question not in tables
                        source = tables.setdefault(question, set())
                    else:
                        source = base[sub]
                    stack += [(i + 1, e) for row in list(source) if (e := match(args, row, env)) is not None]
    return tables


# --- compute ------------------------------------------------------------
edges = make_edges(np.random.default_rng(SEED))
base = {"edge": set(edges), "node": {(i,) for i in range(1, NODES + 1)}}
rules = parse(PROGRAMS[PROGRAM])
goal = rules[-1][0][0]
facts, found_in, semi = forward(rules, base, semi_naive=True)
_, _, naive = forward(rules, base, semi_naive=False)
has_not = any(atom[2] for _, body in rules for atom in body)
tables = {} if has_not else backward(rules, base, (goal, (1, None)))

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1, 1.5], layout="constrained")
grid = np.full((NODES, NODES), np.nan)
for (name, row), r in found_in.items():
    if name == goal:
        grid[row[0] - 1, row[1] - 1] = r
image = left.imshow(grid, cmap="Blues", vmin=0, extent=(.5, NODES + .5, NODES + .5, .5))
left.plot([b for a, b in edges], [a for a, b in edges], "o", color="C1", ms=4, label="given edge")
left.set(title=f"{goal}(X,Y): round in which it was derived", xlabel="Y", ylabel="X")
left.grid(False)
left.legend(loc="lower left")
fig.colorbar(image, ax=left, shrink=0.8)
x = np.arange(1, len(semi) + 1)
right.bar(x - 0.2, naive, 0.4, color="C7", label=f"naive ({sum(naive)} firings)")
right.bar(x + 0.2, semi, 0.4, color="C0", label=f"semi-naive ({sum(semi)} firings)")
right.plot(x, [sum(r == k for r in found_in.values()) for k in x], "o", color="C2", label="new facts")
right.set(title="work per round", xlabel="round", ylabel="rule firings", ylim=(0, 1.35 * max(naive)))
right.legend()

print(f"{len(edges)} edges, {len(found_in)} facts derived in {len(set(found_in.values()))} rounds with news")
print(f"rule firings: naive {sum(naive)}, semi-naive {sum(semi)}")
if tables:
    needed = {(name, row) for (name, _), rows in tables.items() for row in rows}
    print(f"backward, {goal}(1,?): {len(tables[goal, (1, None)])} answers, {len(needed)} facts, "
          f"{len(tables)} tables")
plt.show()
