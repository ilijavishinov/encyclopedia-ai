"""Semantic similarity in taxonomies.

Compares step-counting measures (path, Wu-Palmer) with information-based ones
(Resnik, Lin, Jiang-Conrath) on a small taxonomy with word counts.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
A = "dog"
B = "robin"
MEASURE = "Lin"        # used for the ranking: path, Wu-Palmer, Resnik, Lin, Jiang-Conrath
CORPUS = "general"     # general, zoology, cars, none (= number of descendants)
EXTRA_LEVELS = 3       # 0 to 3 zoological levels inserted under mammal

# concept: (parent, count in general text, in a zoology journal, in a car magazine)
TAXONOMY = {
    "entity": (None, 2, 1, 1), "living thing": ("entity", 2, 6, 1), "animal": ("living thing", 60, 60, 2),
    "mammal": ("animal", 4, 40, 1), "dog": ("mammal", 90, 14, 4), "cat": ("mammal", 60, 10, 1),
    "horse": ("mammal", 50, 12, 2), "bird": ("animal", 40, 60, 1), "robin": ("bird", 4, 40, 1),
    "penguin": ("bird", 4, 50, 1), "plant": ("living thing", 50, 20, 2), "oak": ("plant", 8, 4, 1),
    "rose": ("plant", 20, 2, 1), "artifact": ("entity", 2, 2, 2), "vehicle": ("artifact", 20, 1, 90),
    "car": ("vehicle", 130, 1, 400), "bicycle": ("vehicle", 15, 1, 12), "boat": ("vehicle", 35, 4, 4),
    "furniture": ("artifact", 12, 1, 1), "chair": ("furniture", 40, 1, 2), "table": ("furniture", 70, 8, 3)}
EXTRA = ["therian", "placental", "boreoeutherian"]   # real groups that contain dogs, cats and horses


def build(extra, corpus):
    """Parents and information content of every concept."""
    parent = {k: v[0] for k, v in TAXONOMY.items()}
    column = {"general": 1, "zoology": 2, "cars": 3}.get(corpus)
    count = {k: v[column] if column else 1 for k, v in TAXONOMY.items()}   # "none": every concept counts once
    above = "mammal"
    for name in EXTRA[:extra]:
        parent[name], above = above, name
        count[name] = 0 if column else 1
    if extra:
        parent.update(dict.fromkeys(["dog", "cat", "horse"], above))
    total = dict.fromkeys(parent, 0)
    for k in parent:                       # a mention of "dog" is also a mention of everything above it
        for ancestor in path_to_root(k, parent):
            total[ancestor] += count[k]
    return parent, {k: np.log2(total["entity"] / total[k]) for k in parent}


def path_to_root(k, parent):
    path = [k]
    while parent[path[-1]]:
        path.append(parent[path[-1]])
    return path


def similarities(a, b, parent, ic):
    pa, pb = path_to_root(a, parent), path_to_root(b, parent)
    c = next(k for k in pa if k in pb)                        # lowest common ancestor
    depth_c = len(path_to_root(c, parent))
    steps = len(pa) + len(pb) - 2 * depth_c
    left_over = ic[a] + ic[b] - 2 * ic[c]                     # Jiang-Conrath distance
    return c, steps, {"path": 1 / (1 + steps), "Wu-Palmer": 2 * depth_c / (len(pa) + len(pb)),
                      "Resnik": ic[c], "Lin": 2 * ic[c] / (ic[a] + ic[b]),
                      "Jiang-Conrath": 1 / (1 + left_over)}


# --- compute ------------------------------------------------------------
parent, ic = build(EXTRA_LEVELS, CORPUS)
common, steps, sim = similarities(A, B, parent, ic)
common0, steps0, sim0 = similarities(A, B, *build(0, CORPUS))
leaves = [k for k in TAXONOMY if k not in parent.values() and k != A]
ranking = sorted(((similarities(A, k, parent, ic)[2][MEASURE], k) for k in leaves), reverse=True)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tree", "pair"], ["tree", "rank"]], figsize=(11, 6), width_ratios=[1.6, 1],
                             layout="constrained")
position, rows = {}, iter(range(100))


def place(k, depth=0):
    """Leaves from top to bottom, parents in the middle of their children."""
    children = [c for c in parent if parent[c] == k]
    y = np.mean([place(c, depth + 1) for c in children]) if children else -next(rows)
    position[k] = (depth, y)
    return y


place("entity")
for k, (x, y) in position.items():
    if parent[k]:
        px, py = position[parent[k]]
        ax["tree"].plot([px, px + 0.5, px + 0.5, x], [py, py, y, y], color="0.8", lw=1.2, zorder=1)
    color = "C0" if k in (A, B) else "C1" if k == common else "k"
    ax["tree"].text(x, y, f"{k}\n{ic[k]:.1f} bits", ha="center", va="center", fontsize=8, color=color,
                    weight="bold" if color != "k" else "normal",
                    bbox=dict(fc="white", ec=color, lw=0.7, pad=2))
ax["tree"].set(title="the taxonomy with information content",
               xlim=(-0.5, max(p[0] for p in position.values()) + 0.5))
ax["tree"].axis("off")

names, top = list(sim), max(ic.values())
scale = np.array([1 / top if n == "Resnik" else 1 for n in names])     # bits -> share of the maximum
y = np.arange(5)
ax["pair"].barh(y - 0.19, np.array(list(sim0.values())) * scale, 0.36, color="0.7", label="original taxonomy")
ax["pair"].barh(y + 0.19, np.array(list(sim.values())) * scale, 0.36,
                label=f"+{EXTRA_LEVELS} zoological levels")
ax["pair"].set(title=f"{A} and {B}", xlabel="similarity (Resnik: share of the maximum)", xlim=(0, 1),
               yticks=y, yticklabels=names)
ax["pair"].invert_yaxis()
ax["pair"].legend(loc="lower right")
ax["rank"].barh([k for _, k in ranking], [v for v, _ in ranking],
                color=["C1" if k == B else "C0" for _, k in ranking])
ax["rank"].set(title=f"most similar to {A} ({MEASURE})",
               xlabel="bits" if MEASURE == "Resnik" else "similarity")
ax["rank"].invert_yaxis()

print(f"common ancestor of {A} and {B}: {common} ({ic[common]:.2f} bits)")
print(f"{'measure':<15}{'original':>10}{f'+{EXTRA_LEVELS} levels':>12}")
print(f"{'steps':<15}{steps0:>10}{steps:>12}")
for n in names:
    print(f"{n:<15}{sim0[n]:>10.2f}{sim[n]:>12.2f}")
plt.show()
