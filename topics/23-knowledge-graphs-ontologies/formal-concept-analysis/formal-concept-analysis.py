"""Formal concept analysis: a concept hierarchy computed from a cross table.

Finds all formal concepts with NextClosure, draws the concept lattice and
lists a minimal set of rules (the Duquenne-Guigues basis) that the table obeys.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TABLE = "water"     # water, planets, random
MIN_OBJECTS = 0     # iceberg: hide concepts with fewer objects
FLIPPED_CELLS = 0
DENSITY = 0.5       # share of crosses in the random table
SEED = 1

ATTRIBUTES = ["needs water", "lives in water", "lives on land", "needs chlorophyll", "two seed leaves",
              "one seed leaf", "can move", "has limbs", "suckles young"]
WATER = {"leech": "110000100", "bream": "110000110", "frog": "111000110", "dog": "101000111",
         "spike-weed": "110101000", "reed": "111101000", "bean": "101110000", "maize": "101101000"}

PLANETS = {"Mercury": "1001001", "Venus": "1001001", "Earth": "1001010", "Mars": "1001010",
           "Jupiter": "0010110", "Saturn": "0010110", "Uranus": "0100110", "Neptune": "0100110"}

rng = np.random.default_rng(SEED)
if TABLE in ("water", "planets"):
    data = WATER if TABLE == "water" else PLANETS
    attributes = ATTRIBUTES if TABLE == "water" else [
        "small", "medium", "large", "near the sun", "far from the sun", "has a moon", "no moon"]
    objects, table = list(data), np.array([[c == "1" for c in row] for row in data.values()])
else:
    objects, attributes = [f"g{i}" for i in range(1, 9)], [f"m{j}" for j in range(1, 9)]
    table = rng.random((8, 8)) < DENSITY
for k in rng.choice(table.size, FLIPPED_CELLS, replace=False):
    table.flat[k] = ~table.flat[k]
M = len(attributes)


def extent(B):
    """B' : the objects that have every attribute in B."""
    return frozenset(i for i in range(len(objects)) if all(table[i, j] for j in B))


def intent(A):
    """A' : the attributes that all objects in A share."""
    return frozenset(j for j in range(M) if all(table[i, j] for i in A))


def closure(B):
    return intent(extent(B))


def all_closed(close):
    """NextClosure (Ganter, 1984): visit every closed set exactly once, in a fixed order."""
    A = close(frozenset())
    yield A
    while len(A) < M:
        for i in reversed(range(M)):
            if i in A:
                continue
            small = frozenset(j for j in A if j < i)
            B = close(small | {i})
            if min(B - small) >= i:        # nothing smaller than i was added: B is the next one
                A = B
                break
        yield A


def stem_base():
    """Rules X -> Y from which all others follow: X is closed under the other rules but not in the data."""
    rules = []

    def close(B):
        changed = True
        while changed:
            changed = False
            for X, Y in rules:
                if X < B and not Y <= B:
                    B, changed = B | Y, True
        return B

    for B in all_closed(close):
        if closure(B) != B:
            rules.append((B, closure(B)))
    return rules


# --- compute ------------------------------------------------------------
concepts = sorted(((extent(B), B) for B in all_closed(closure)), key=lambda c: (-len(c[0]), len(c[1])))
shown = [c for c in concepts if len(c[0]) >= MIN_OBJECTS]
above = {k: [j for j, d in enumerate(shown) if c[0] < d[0]] for k, c in enumerate(shown)}
edges = [(k, j) for k in above for j in above[k] if not any(shown[i][0] < shown[j][0] for i in above[k])]

# layout: level = longest way down from the top, then sort each level by the mean position of its neighbours
level = {}
for k in range(len(shown)):
    level[k] = 1 + max((level[j] for j in above[k]), default=-1)
rows = [[k for k in level if level[k] == lv] for lv in range(max(level.values()) + 1)]
x = {k: (p + 1) / (len(r) + 1) for r in rows for p, k in enumerate(r)}
for sweep in range(24):
    for r in (rows if sweep % 2 == 0 else rows[::-1]):
        linked = {k: [j for a, b in edges for j in (a, b) if k in (a, b) and j != k] for k in r}
        side = {k: [j for j in linked[k] if (level[j] < level[k]) == (sweep % 2 == 0)] or linked[k]
                for k in r}
        r.sort(key=lambda k: np.mean([x[j] for j in side[k]]) if side[k] else x[k])
        x.update({k: (p + 1) / (len(r) + 1) for p, k in enumerate(r)})

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.4), width_ratios=[1, 1.5], layout="constrained")
left.imshow(table, vmin=0, vmax=1.6)
left.set_xticks(range(M), attributes, rotation=50, ha="right")
left.set_yticks(range(len(objects)), objects)
left.grid(False)
left.set_title("the cross table")
for k, j in edges:
    right.plot([x[k], x[j]], [-level[k], -level[j]], color="0.75", lw=1.2, zorder=1)
right.scatter([x[k] for k in level], [-level[k] for k in level],
              s=[25 + 12 * len(c[0]) for c in shown], zorder=2)
for k, (A, B) in enumerate(shown):
    new_attributes = [attributes[j] for j in range(M) if closure({j}) == B]       # each label is written once
    new_objects = [objects[i] for i in range(len(objects)) if intent({i}) == B]
    right.annotate("\n".join(new_attributes), (x[k], -level[k]), (0, 8), textcoords="offset points",
                   ha="center", fontsize=8.5, weight="bold")
    right.annotate("\n".join(new_objects), (x[k], -level[k]), (0, -8), textcoords="offset points",
                   ha="center", va="top", fontsize=8.5, color="0.35")
right.set(title=f"concept lattice: {len(shown)} of {len(concepts)} concepts", xlim=(0, 1))
right.margins(y=0.08)
right.axis("off")

rules = stem_base()
print(f"objects {len(objects)}, attributes {M}, concepts {len(concepts)}, rules in the basis {len(rules)}")
for X, Y in sorted(rules, key=lambda r: -len(extent(r[0]))):
    if extent(X):
        left_side = ", ".join(attributes[j] for j in sorted(X)) or "everything"
        right_side = ", ".join(attributes[j] for j in sorted(Y - X))
        print(f"  {left_side} -> {right_side}  ({len(extent(X))} objects)")
plt.show()
