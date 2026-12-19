"""Complex logical queries on knowledge graphs, in the style of Query2Box.

Answers multi-step questions on a graph with missing links twice: by following
the stored links, and by moving and intersecting boxes on a map of the entities.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "pi"         # any key of SHAPES
MISSING = 0.3        # share of links that are not in the graph
MAP_ERROR = 0.2      # distance between the map the method knows and the real positions
QUESTION = 0         # which of the random questions is drawn
SEED = 3

N, WIDTH, HEIGHT = 110, 18, 11
RELATIONS = [("trained", (2.6, 1.4), (1.5, 1.5)), ("works with", (-1.2, 2.8), (1.6, 1.3)),
             ("cites", (1.8, -2.4), (1.4, 1.6)), ("funds", (-2.4, -1.4), (1.5, 1.5))]
SHIFT, WIDEN = np.array([r[1] for r in RELATIONS]), np.array([r[2] for r in RELATIONS])
# branches (start person, relation, relation, ...), how to join them, one more step at the end
SHAPES = {
    "1p": ([(0, 0)], "and", None), "2p": ([(0, 0, 1)], "and", None), "3p": ([(0, 0, 1, 2)], "and", None),
    "2i": ([(0, 0), (1, 2)], "and", None), "pi": ([(0, 0, 1), (1, 2)], "and", None),
    "ip": ([(0, 0), (1, 2)], "and", 1), "2u": ([(0, 0), (1, 2)], "or", None),
          "2in": ([(0, 0), (1, 2)], "not", None),
}

# --- the world: a link (i, r, j) exists if j really stands in the box of i under relation r ---
rng = np.random.default_rng(SEED)
place = rng.uniform(0.4, (WIDTH - 0.4, HEIGHT - 0.4), (N, 2))                   # the map the method knows
real = place + MAP_ERROR * rng.normal(size=(N, 2))
gap = abs(real[None, None, :] - (real[None, :, None] + SHIFT[:, None, None]))   # relation, i, j, coordinate
LINKS = (gap <= WIDEN[:, None, None]).all(-1) & ~np.eye(N, dtype=bool)
luck = rng.random(LINKS.shape)


# --- way 1: follow the stored links --------------------------------------
def follow(start_people, missing):
    """Sets are yes/no vectors; one step replaces a set by everybody it links to."""
    graph = LINKS & (luck >= missing)
    branches, join, last = SHAPES[SHAPE]
    sets = []
    for start, *relations in branches:
        s = np.arange(N) == start_people[start]
        for r in relations:
            s = graph[r][s].any(0)
        sets.append(s)
    out = sets[0]
    if len(sets) == 2:
        out = {"and": sets[0] & sets[1], "or": sets[0] | sets[1], "not": sets[0] & ~sets[1]}[join]
    return graph[last][out].any(0) if last is not None else out


# --- way 2: move boxes on the map ------------------------------------------
def region(start_people):
    """Boxes are (centre, half width). Following a relation shifts and widens, 'and' intersects."""
    branches, join, last = SHAPES[SHAPE]
    boxes, trail = [], []
    for start, *relations in branches:
        c, o = place[start_people[start]], np.zeros(2)
        for r in relations:
            c, o = c + SHIFT[r], o + WIDEN[r]
            trail.append((c, o))
        boxes.append((c, o))
    if join == "and" and len(boxes) == 2:
        low = np.maximum(boxes[0][0] - boxes[0][1], boxes[1][0] - boxes[1][1])
        high = np.minimum(boxes[0][0] + boxes[0][1], boxes[1][0] + boxes[1][1])
        boxes = [((low + high) / 2, np.maximum(0, (high - low) / 2))]
    if last is not None:
        boxes = [(boxes[0][0] + SHIFT[last], boxes[0][1] + WIDEN[last])]
    inside = [(abs(place - c) <= o).all(1) for c, o in boxes]
    if len(inside) == 1:
        return inside[0], boxes, trail
    return (inside[0] | inside[1] if join == "or" else inside[0] & ~inside[1]), boxes, trail


def f1(found, truth):
    return 2 * (found & truth).sum() / max(1, found.sum() + truth.sum())


# --- compute: 40 random questions with 3 to 25 true answers ----------------
questions = []
for _ in range(20000):
    people = rng.choice(N, 2, replace=False)
    n_true = follow(people, 0).sum()
    does_something = SHAPE != "2in" or n_true < LINKS[0][people[0]].sum()       # "not" must remove somebody
    if 3 <= n_true <= 25 and does_something:
        questions.append(people)
    if len(questions) == 40:
        break
truths = [follow(q, 0) for q in questions]
grid = np.linspace(0, 0.8, 9)
links_f1 = [np.mean([f1(follow(q, m), t) for q, t in zip(questions, truths)]) for m in grid]
links_now = np.mean([f1(follow(q, MISSING), t) for q, t in zip(questions, truths)])
region_f1 = np.mean([f1(region(q)[0], t) for q, t in zip(questions, truths)])

people, truth = questions[QUESTION], truths[QUESTION]
found = follow(people, MISSING)
inside, boxes, trail = region(people)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["curve", "beta"]], figsize=(9, 8), height_ratios=[1.7, 1],
                             layout="constrained")
m = ax["map"]
for (c, o), color, lw in [(b, "C3", 1) for b in trail] + [(b, "C0", 3) for b in boxes]:
    m.add_patch(plt.Rectangle(c - o, *(2 * o), facecolor=color, alpha=0.08))
    m.add_patch(plt.Rectangle(c - o, *(2 * o), fill=False, edgecolor=color, lw=lw))
m.scatter(*place.T, s=10, color="0.6")
for who, color, marker, label in [(truth & found, "C2", "o", "true, reached over stored links"),
                                  (truth & ~found, "C4", "o", "true, lost by link following"),
                                  (inside & ~truth, "k", "x", "in the region, not true"),
                                  (found & ~truth, "C7", "s", "returned by the links, not true")]:
    if who.any():
        m.scatter(*place[who].T, s=45, color=color, marker=marker, label=label, zorder=3)
used = sorted({b[0] for b in SHAPES[SHAPE][0]})
m.scatter(*place[people[used]].T, s=110, color="k", marker="*", label="start people", zorder=4)
m.set(title=f"question shape '{SHAPE}'", xticks=[], yticks=[], xlim=(-0.5, WIDTH + 0.5),
      ylim=(-0.5, HEIGHT + 0.5))
m.grid(False)
m.legend(loc="upper right", fontsize=8)

ax["curve"].plot(grid, links_f1, color="C2", label="following stored links")
ax["curve"].axhline(region_f1, color="C0", label="region on the map")
ax["curve"].axvline(MISSING, color="0.6", ls="--")
ax["curve"].set(title="average over 40 questions", xlabel="share of links missing", ylabel="F1",
                ylim=(0, 1.05))
ax["curve"].legend(fontsize=8)

x = np.linspace(0.004, 0.996, 300)                    # BetaE in one dimension
a, b = np.array([9 * 0.35, 9 * 0.65]), np.array([9 * 0.7, 9 * 0.3])
for shape, color, label in [(a, "C3", "set A"), (b, "C6", "set B"), ((a + b) / 2, "C0", "A and B"),
                            (1 / b, "C7", "not B")]:
    ax["beta"].plot(x, np.minimum(4, beta.pdf(x, *shape)), color=color, label=label)
ax["beta"].set(title="BetaE, one dimension", xlabel="position", ylabel="density")
ax["beta"].legend(fontsize=8)

print(f"question             {SHAPE}, {truth.sum()} true answers")
print(f"following links      {(found & truth).sum()} found, {(found & ~truth).sum()} wrong "
      f"({MISSING:.0%} of links missing)")
print(f"region on the map    {(inside & truth).sum()} found, {(inside & ~truth).sum()} wrong")
print(f"average F1           links {links_now:.2f}, region {region_f1:.2f}")
plt.show()
