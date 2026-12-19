"""Mapping databases to knowledge graphs.

Turns three small tables into triples with mapping rules, and answers the same
question twice: on the triples, and as generated SQL on the original tables.
"""
import itertools
import re
import sqlite3

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MAPPING = "id"      # id, mail (how people are named), direct (automatic mapping)
QUESTION = "pump"   # pump, research, names
REFRESH_HOURS = 24  # the copied graph is rebuilt every ... hours
CHANGES_PER_DAY = 1.0
SEED = 11

TABLES = {
    "employee": ("id, name, mail, dept", [(1, "Ana", "ana@x", 10), (2, "Ben", "ben@x", 10),
                                          (3, "Cleo", "cleo@x", 20),
                                          (4, "Dev", "dev@x", 20), (5, "Eli", "eli@x", 30)]),
    "dept": ("id, label", [(10, "Sales"), (20, "Research"), (30, "Service")]),
    "ticket": ("no, agent, product", [(501, "ben@x", "Pump"), (502, "dev@x", "Valve"), (503, "dev@x", "Pump"),
                                      (504, "eli@x", "Valve")]),
}
CUSTOM = """employee: person/{KEY} ; name {name} ; worksIn dept/{dept}
dept: dept/{id} ; name {label}
ticket: ticket/{no} ; handledBy person/{agent} ; about product/{product}"""
MAPPINGS = {
    "id": CUSTOM.replace("KEY", "id"),
    "mail": CUSTOM.replace("KEY", "mail"),
    "direct": """employee: employee/{id} ; employee#name {name} ; employee#mail {mail} ; employee#dept dept/{dept}
dept: dept/{id} ; dept#label {label}
ticket: ticket/{no} ; ticket#agent {agent} ; ticket#product {product}""",
}
QUESTIONS = {       # patterns with ?variables; the answer is ?n
    "pump": [("?t", "about", "product/Pump"), ("?t", "handledBy", "?p"), ("?p", "worksIn", "?d"),
             ("?d", "name", "?n")],
    "research": [("?d", "name", "Research"), ("?p", "worksIn", "?d"), ("?p", "name", "?n")],
    "names": [("?x", "name", "?n")],
}


def parse(text):
    """Each rule becomes (table, name pattern, [(relation, value pattern), ...])."""
    def pattern(s):
        return re.fullmatch(r"([^{}]*)\{(\w+)\}", s.strip()).groups()
    rules = []
    for line in text.splitlines():
        table, rest = line.split(":", 1)
        name, *columns = rest.split(";")
        rules.append((table, pattern(name), [(c.split()[0], pattern(c.split()[1])) for c in columns]))
    return rules


def materialize(rules, db):
    """Run every rule on every row: the copied graph, as a set of triples."""
    triples = {}
    for table, (pre, key), columns in rules:
        for relation, (pre2, col) in columns:
            for a, b in db.execute(f"SELECT {key}, {col} FROM {table}"):
                # True: a link, False: a plain value
                triples[(f"{pre}{a}", relation, f"{pre2}{b}")] = pre2 != ""
    return triples


def ask_graph(patterns, triples):
    """Match the patterns one after the other, keeping every consistent filling of the variables."""
    solutions = [{}]
    for s, p, o in patterns:
        found = []
        for env in solutions:
            for a, relation, b in triples:
                s_ok = env.get(s, a) == a if s[0] == "?" else s == a
                o_ok = env.get(o, b) == b if o[0] == "?" else o == b
                if relation == p and s_ok and o_ok:
                    found.append({**env, s: a, o: b})
        solutions = found
    return sorted({env["?n"] for env in solutions})


def unfold(patterns, rules):
    """Replace each pattern by the tables that can produce it; drop combinations whose names cannot match."""
    sources = [[(t, name, value) for t, name, cols in rules for rel, value in cols if rel == p] for _, p,
               _ in patterns]
    combos, queries = list(itertools.product(*sources)), []
    for combo in combos:
        alias, tables, where, seen, possible = {}, [], [], {}, True
        for (s, _, o), (table, name, value) in zip(patterns, combo):
            # same thing from the same table: one reference is enough
            if (s, table) not in alias:
                tables.append(table)
                alias[s, table] = f"t{len(tables)}"
            for term, (pre, col) in [(s, name), (o, value)]:
                here = f"{alias[s, table]}.{col}"
                # a constant: the prefix must fit, the rest becomes a filter
                if term[0] != "?":
                    possible &= term.startswith(pre)
                    where.append(f"{here} = '{term[len(pre):]}'")
                elif term in seen:                    # seen before: same prefix, then a join on the columns
                    possible &= seen[term][0] == pre
                    where += [f"{seen[term][1]} = {here}"] * (seen[term][1] != here)
                else:
                    seen[term] = (pre, here)
        if possible:
            source = ", ".join(f"{t} t{i}" for i, t in enumerate(tables, 1))
            condition = " WHERE " + " AND ".join(where) if where else ""
            queries.append(f"SELECT {seen['?n'][1]} FROM {source}{condition}")
    return queries, len(combos)


# --- compute ------------------------------------------------------------
db = sqlite3.connect(":memory:")
for table, (columns, rows) in TABLES.items():
    db.execute(f"CREATE TABLE {table} ({columns})")
    db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
rules, patterns = parse(MAPPINGS[MAPPING]), QUESTIONS[QUESTION]
triples = materialize(rules, db)
queries, combinations = unfold(patterns, rules)
answers_graph = ask_graph(patterns, triples)
answers_sql = sorted({str(row[0]) for q in queries for row in db.execute(q)})

links = [(s, p, o) for (s, p, o), is_link in triples.items() if is_link]
nodes = list(dict.fromkeys([s for s, _, _ in triples] + [o for _, _, o in links]))
# connected parts: let the smallest name spread along the links
part = {v: v for v in nodes}
for _ in nodes:
    for s, _, o in links:
        part[s] = part[o] = min(part[s], part[o])

# outdated share: 400 rows, each changes after an exponential waiting time, a new draw after every refresh
u = CHANGES_PER_DAY / 24
step = min(0.5, REFRESH_HOURS / 12)
hours = np.arange(step / 2, 144, step)
cycle, since = np.divmod(hours, REFRESH_HOURS)
first_change = np.random.default_rng(SEED).exponential(1 / u, (400, int(cycle.max()) + 1))
stale = (first_change[:, cycle.astype(int)] < since).mean(0)
average = 1 - (1 - np.exp(-u * REFRESH_HOURS)) / (u * REFRESH_HOURS)

# --- draw ---------------------------------------------------------------
fig, (ax, low) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[2, 1], layout="constrained")
kinds = [k for k in ["dept", "person", "employee", "ticket",
                     "product"] if any(v.startswith(k + "/") for v in nodes)]
colors = {"dept": "C1", "person": "C0", "employee": "C0", "ticket": "C2", "product": "C3"}
position = {}
for x, kind in enumerate(kinds):                      # one column per kind of thing
    column = [v for v in nodes if v.startswith(kind + "/")]
    for y, v in zip(np.linspace(1, 0, len(column) + 2)[1:-1], column):
        position[v] = (x, y)
        value = ", ".join(o for (s, _, o), is_link in triples.items() if s == v and not is_link)
        ax.plot(x, y, "o", ms=10, color=colors[kind])
        ax.annotate(f"{v}  {value}", (x, y), (0, 9), textcoords="offset points", ha="center", fontsize=8)
for s, p, o in links:
    ax.annotate("", position[o], position[s], arrowprops=dict(arrowstyle="->", color="0.5", shrinkA=6,
                                                              shrinkB=6))
ax.set(title=f"graph made by the mapping '{MAPPING}'", xlim=(-0.4, len(kinds) - 0.6), ylim=(0, 1.02))
ax.axis("off")
low.plot(hours, stale, color="C1", label="copied graph (simulated)")
low.axhline(average, color="k", ls="--", label="its average, formula")
low.axhline(0, color="C0", lw=3, label="virtual graph")
low.set(title="outdated rows", xlabel="hours", ylabel="share of rows", xticks=range(0, 145, 24),
        ylim=(-0.02, 1.35 * stale.max()))
low.legend(loc="upper right", ncols=3)

print(f"triples                  {len(triples)} in {len(set(part.values()))} separate part(s)")
print(f"SQL combinations         {combinations} possible, {len(queries)} kept")
for q in queries:
    print("   ", q)
print(f"answers from the graph   {answers_graph}")
print(f"answers from the tables  {answers_sql}")
print(f"average outdated share   {average:.1%} (simulated {stale.mean():.1%})")
plt.show()
