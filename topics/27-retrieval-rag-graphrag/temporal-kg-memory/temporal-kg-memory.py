"""Temporal knowledge-graph memory: facts that expire.

Keeps a bi-temporal table of facts (true from/until, believed from/until), asks it about every month
from the point of view of every month, and compares it with overwriting and with a pile of messages.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
MEMORY = "graph"       # graph (two clocks), overwrite, pile (newest message wins)
WORLD_MONTH = 2        # your question: about which month (0 = January of year 1) ...
MEMORY_MONTH = 20      # ... and with the knowledge of which month
RETRIEVED = 2          # messages retrieved from the pile
NOTICED = 0.95         # chance that the LLM notices a contradiction
DELAY = 1.0            # typical delay until a change is mentioned, in months
SEED = 0

MONTHS, OPEN = 24, np.inf
# told in month, employer, true from, true until
MESSAGES = [(0, "Acme", 0, OPEN, "I just started at Acme."),
            (7, "Birch", 6, OPEN, "I moved to Birch last month."),
            (12, "Cedar", 4, 6, "Before Birch I spent two months at Cedar."),
            (16, "Dune", 19, OPEN, "I start at Dune in three months.")]
EMPLOYERS = [m[1] for m in MESSAGES]


NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def month(t):
    return "open" if t == OPEN else f"{NAMES[int(t) % 12]} Y{int(t) // 12 + 1}"


def bitemporal_table(messages):
    """Every row: value, true from, true until, believed from, believed until. No row is ever deleted."""
    rows = []
    for told, value, start, end, _ in messages:
        for row in [r for r in rows if r[4] == OPEN and r[1] < end and start < r[2]]:     # contradicted facts
            row[4] = told                                          # stop believing the old version ...
            if row[1] < start:
                rows.append([row[0], row[1], start, told, OPEN])   # ... but keep the part before
            if end < row[2]:
                rows.append([row[0], end, row[2], told, OPEN])     # ... and the part after
        rows.append([value, start, end, told, OPEN])
    return rows


table = bitemporal_table(MESSAGES)


def answer(memory, t, known):
    """Where did Ana work in month t, according to a memory in the month `known`?"""
    if memory == "graph":
        return next((v for v, a, b, c, d in table if a <= t < b and c <= known < d), None)
    heard = [m for m in MESSAGES if m[0] <= known]
    if memory == "pile":                                           # newest message written by then
        heard = [m for m in heard if m[0] <= t] or heard[:1]
    return heard[-1][1]


truth = [answer("graph", t, MONTHS) for t in range(MONTHS)]
number = lambda v: EMPLOYERS.index(v) if v else -1
plane = {m: np.array([[number(answer(m, t, k)) for t in range(MONTHS)] for k in range(MONTHS)])
         for m in ("graph", "overwrite", "pile")}
right = {m: p == np.array([number(v) for v in truth]) for m, p in plane.items()}

# --- simulation: many people whose employer changes again and again ---
rng = np.random.default_rng(SEED)
PEOPLE = 4000


def simulate(versions, about_now):
    """Share of right answers of graph, overwrite and pile after some number of changes."""
    gaps = np.where(np.arange(versions) > 0, 1 + rng.exponential(5, (PEOPLE, versions)), 0)
    start = gaps.cumsum(1)
    told = np.maximum.accumulate(start + rng.exponential(DELAY, start.shape), axis=1)
    end = told[:, -1] + 3
    t = end if about_now else rng.random(PEOPLE) * end
    true = (start <= t[:, None]).sum(1) - 1
    missed = (rng.random((PEOPLE, versions)) > NOTICED) & (np.arange(versions) < true[:, None])
    graph = rng.random(PEOPLE) < 1 / (1 + missed.sum(1))           # old facts still look valid: pick one at random
    similar = rng.random((PEOPLE, versions)).argsort(1) < RETRIEVED          # all versions match equally well
    dated = similar & (told <= t[:, None])
    newest = versions - 1 - dated[:, ::-1].argmax(1)
    pile = np.where(dated.any(1), newest, similar.argmax(1)) == true
    return graph.mean(), (true == versions - 1).mean(), pile.mean()


versions = np.arange(1, 11)
curves = {now: np.array([simulate(v, now) for v in versions]) for now in (True, False)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained", width_ratios=[1.35, 1, 1])
colors = ["C0", "C1", "C2", "C6"]
ax[0].pcolormesh(plane[MEMORY], cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5, alpha=0.6, linewidth=0)
for k, t in np.argwhere(~right[MEMORY]):
    ax[0].plot([t + 0.2, t + 0.8], [k + 0.2, k + 0.8], color="k", lw=0.8, alpha=0.6)
for told, _, _, _, text in MESSAGES:
    ax[0].axhline(told, color="k", ls=":", lw=1)
    ax[0].text(23.7, told + 0.45, text, fontsize=8.5, weight="bold", ha="right")
for i, name in enumerate(EMPLOYERS):
    ax[0].plot([], [], "s", color=colors[i], alpha=0.6, label=name)
ax[0].plot(WORLD_MONTH + 0.5, MEMORY_MONTH + 0.5, "ko", ms=9, mec="w", label="your question")
ticks = range(0, MONTHS, 6)
ax[0].set(title=f"answers of the memory '{MEMORY}'; slash = wrong", xlabel="month the question is about",
          ylabel="month of the memory", xticks=ticks, yticks=ticks, xticklabels=map(month, ticks),
          yticklabels=map(month, ticks))
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=5, columnspacing=1, handletextpad=0.3)
for a, (now, title) in zip(ax[1:], [(True, "what is true now?"), (False, "what was true back then?")]):
    lines = [("temporal graph", "C0"), ("overwrite", "C1"), (f"pile, top {RETRIEVED}", "C3")]
    for i, (label, color) in enumerate(lines):
        a.plot(versions, curves[now][:, i], "o-", ms=4, color=color, label=label)
    a.set(title=title, xlabel="versions of the same fact", ylim=(0, 1.04))
ax[1].set_ylabel("right answers")
ax[2].legend()

print(f"{'works at':<10}{'true from':<11}{'until':<9}{'believed from':<15}until")
for v, a, b, c, d in table:
    print(f"{v:<10}{month(a):<11}{month(b):<9}{month(c):<15}{month(d)}")
print(f"{month(WORLD_MONTH)}, as known in {month(MEMORY_MONTH)}: {answer(MEMORY, WORLD_MONTH, MEMORY_MONTH)}"
      f" (truth: {truth[WORLD_MONTH]})")
for m, r in right.items():
    print(f"{m:<10}asked today about any month: {r[-1].mean():.0%} right; whole plane: {r.mean():.0%}")
for now, c in curves.items():
    print(f"5 versions, {'now' if now else 'back then'}: "
          f"graph {c[4, 0]:.0%}, overwrite {c[4, 1]:.0%}, pile {c[4, 2]:.0%}")
plt.show()
