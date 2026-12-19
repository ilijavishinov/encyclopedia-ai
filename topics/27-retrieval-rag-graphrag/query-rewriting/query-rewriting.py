"""Query rewriting & expansion: move the search point to where the answer is.

Simulates passages on a flat "meaning map" and four kinds of troublesome questions,
then compares five ways to search: as asked, multi-query, HyDE, step-back, decomposition.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 5               # passages kept
N_REWRITES = 4      # texts written by the LLM (multi-query and HyDE)
STYLE_GAP = 0.10    # questions live this far from the documents they ask about
HYDE_ERROR = 0.06   # how wrong an imagined answer is
SEED = 4
QUESTIONS = 400     # simulated questions per kind

KINDS = ["other style", "sloppy wording", "too specific", "two facts"]
METHODS = ["as asked", "multi-query", "HyDE", "step-back", "decompose"]
PER_TOPIC = 15      # passage 0 of a topic is its general overview
GAP = STYLE_GAP * np.array([0.87, 0.5])
rng = np.random.default_rng(SEED)

# --- the collection: 15 topics on a 5 x 3 grid ---------------------------
grid = np.array([[0.17 + 0.33 * (t % 5), 0.17 + 0.33 * (t // 5)] for t in range(15)])
centres = grid + rng.uniform(-0.04, 0.04, grid.shape)
spread = np.where(np.arange(PER_TOPIC) == 0, 0.012, 0.065)
passages = (centres[:, None] + rng.normal(size=(15, PER_TOPIC, 2)) * spread[:, None]).reshape(-1, 2)


def ask(kind):
    """A question: its meaning (ideal search points), the passages that answer it, where it lands."""
    topic, other = rng.choice(15, 2, replace=False)
    gold = [topic * PER_TOPIC + rng.integers(1, PER_TOPIC)]
    intent = passages[gold]
    if kind == "too specific":         # the answer follows from the overview, the question is far out
        angle = rng.uniform(0, 2 * np.pi)
        gold = [topic * PER_TOPIC]
        intent = centres[[topic]] + 0.12 * np.array([np.cos(angle), np.sin(angle)])
    if kind == "two facts":
        gold.append(other * PER_TOPIC + rng.integers(1, PER_TOPIC))
        intent = passages[gold]
    gap = GAP if kind == "other style" else 0 * GAP
    noise = 0.075 if kind == "sloppy wording" else 0.02   # accidents of wording
    asked = intent.mean(0) + gap + noise * rng.normal(size=2)
    return dict(intent=intent, gold=gold, gap=gap, noise=noise, asked=asked, topic=centres[topic])


def rewrite(q, method):
    """The points that are really searched."""
    middle, asked = q["intent"].mean(0), q["asked"]
    shared, own = rng.normal(size=2), rng.normal(size=(N_REWRITES, 2))
    if method == "multi-query":        # same meaning, new accidents of wording, a shared misreading
        return np.vstack([asked, middle + q["gap"] + q["noise"] * (0.4 * shared + 0.9 * own)])
    if method == "HyDE":               # imagined answers: no style gap, but invented facts
        imagined = middle + HYDE_ERROR * (0.6 * shared + 0.8 * own)
        return np.vstack([asked, imagined]).mean(0, keepdims=True)
    if method == "step-back":          # the general question is searched in addition
        return np.vstack([asked, q["topic"] + q["gap"] + 0.015 * shared])
    if method == "decompose" and len(q["intent"]) > 1:
        return q["intent"] + q["gap"] + q["noise"] * rng.normal(size=(2, 2))
    return asked[None]


def search(points, depth=20):
    """Nearest passages for every point, merged by reciprocal rank fusion."""
    score = np.zeros(len(passages))
    for p in points:
        nearest = np.argsort(((passages - p) ** 2).sum(1))[:depth]
        score[nearest] += 1 / (60 + np.arange(1, depth + 1))
    return np.argsort(-score, kind="stable")[:K]


# --- compute ------------------------------------------------------------
recall = np.zeros((len(KINDS), len(METHODS)))
for a, kind in enumerate(KINDS):
    for _ in range(QUESTIONS):
        q = ask(kind)
        recall[a] += [np.isin(q["gold"], search(rewrite(q, m))).mean() / QUESTIONS for m in METHODS]

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.75, 1])
REMEDY = dict(zip(KINDS, ["HyDE", "multi-query", "step-back", "decompose"]))
for ax, (kind, method) in zip(top.subplots(2, 2).flat, REMEDY.items()):
    while True:                        # pick an example where the rewrite makes the difference
        q = ask(kind)
        points = rewrite(q, method)
        found = search(points)
        if np.isin(q["gold"], found).all() and not np.isin(q["gold"], search(q["asked"][None])).all():
            break
    ax.scatter(*passages.T, s=8, color="0.6")
    ax.scatter(*passages[found].T, s=28, color="C0", label=f"top {K}")
    ax.scatter(*points.T, s=26, color="C6", label="searched points")
    ax.plot(*q["asked"], "kx", ms=8, mew=2.5, label="question as asked")
    ax.scatter(*passages[q["gold"]].T, s=110, marker="*", color="C1", edgecolor="white", label="answer")
    ax.set(title=f"{kind}: {method}", xticks=[], yticks=[], aspect="equal")
    ax.grid(False)
top.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=4)

ax = bottom.subplots()
ax.imshow(recall, vmin=0, vmax=1, aspect="auto")
for (a, b), v in np.ndenumerate(recall):
    ax.text(b, a, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.5 else "k")
ax.set(title=f"share of needed passages in the top {K}", xticks=range(5), xticklabels=METHODS,
       yticks=range(4), yticklabels=KINDS)
ax.grid(False)

print(f"{f'recall@{K}':<17}" + "".join(f"{m:>13}" for m in METHODS))
for kind, row in zip(KINDS, recall):
    print(f"{kind:<17}" + "".join(f"{v:>13.0%}" for v in row))
plt.show()
