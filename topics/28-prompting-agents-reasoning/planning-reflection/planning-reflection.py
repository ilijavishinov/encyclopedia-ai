"""Planning & reflection: learning from a failed attempt without any training.

An agent plans a route on a map, but some doors are locked and it does not know which. Three strategies:
try again without notes, write a note after each failure (Reflexion), or plan anew on the spot.
"""
from collections import deque

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRATEGY = "reflect"  # shown on the map: "retry", "reflect", "replan"
DOORS = 14            # locked doors that the agent does not know
TRUE_NOTES = 0.9      # chance that a note names the true cause of the failure
NOTES_KEPT = 6        # older notes are forgotten
STEPS_ALLOWED = 26    # per trial
MAPS = 160            # maps for the averages
SEED = 1              # the map that is drawn

COLS, ROWS, TRIALS = 17, 9, 12
START, GOAL = (4, 0), (4, COLS - 1)
NAMES = {"retry": "try again, no notes", "reflect": "reflection", "replan": "replanning"}
COLORS = {"retry": "C1", "reflect": "C0", "replan": "C2"}


def neighbours(cell):
    r, c = cell
    around = [(r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c)]
    return [(a, b) for a, b in around if 0 <= a < ROWS and 0 <= b < COLS]


def plan(blocked, start, rng):
    """A random shortest path that avoids the blocked cells, or None. Breadth-first search from the goal."""
    steps_to_goal, queue = {GOAL: 0}, deque([GOAL])
    while queue:
        cell = queue.popleft()
        for n in neighbours(cell):
            if n not in steps_to_goal and n not in blocked:
                steps_to_goal[n] = steps_to_goal[cell] + 1
                queue.append(n)
    if start not in steps_to_goal:
        return None
    path = [start]
    while path[-1] != GOAL:
        better = [n for n in neighbours(path[-1]) if steps_to_goal.get(n, 999) < steps_to_goal[path[-1]]]
        path.append(better[rng.integers(len(better))])
    return path


def make_map(rng):
    """Known walls and unknown locked doors. There is always a way to the goal."""
    cells = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in (START, GOAL)]
    while True:
        is_wall = rng.random(len(cells)) < 0.2
        walls = {cell for cell, w in zip(cells, is_wall) if w}
        free = [cell for cell in cells if cell not in walls]
        doors = {free[i] for i in rng.permutation(len(free))[:DOORS]}
        if plan(walls | doors, START, rng):
            return walls, doors


def one_trial(walls, doors, notes, strategy, rng):
    """Returns the way walked, the doors that were hit, and the last plan."""
    believed = walls | set(notes)
    path, walk, hit = plan(believed, START, rng), [START], []
    for _ in range(STEPS_ALLOWED):
        target = path[path.index(walk[-1]) + 1]
        if target not in doors:
            walk.append(target)
            if target == GOAL:
                break
            continue
        hit.append(target)
        if strategy != "replan":
            break                                      # the trial is over
        believed.add(target)                           # the door is seen: plan anew from here
        path = plan(believed, walk[-1], rng)
    return walk, hit, path


def solve(world, strategy, true_notes, rng):
    """Up to 12 trials. Returns a log: (way, doors hit, notes before the trial)."""
    walls, doors = world
    notes, log = [], []
    for _ in range(TRIALS):
        while plan(walls | set(notes), START, rng) is None:
            notes.pop(0)                               # the notes close every way: drop the oldest
        walk, hit, path = one_trial(walls, doors, notes, strategy, rng)
        log.append((walk, hit, list(notes)))
        if walk[-1] == GOAL:
            break
        if strategy == "reflect" and hit:              # blame the true door, or some other cell of the plan
            others = [cell for cell in path if cell not in (hit[0], START, GOAL)]
            blamed = hit[0] if rng.random() < true_notes else others[rng.integers(len(others))]
            notes = ([n for n in notes if n != blamed] + [blamed])[-NOTES_KEPT:]
    return log


def solved_by_trial(worlds, strategy, true_notes=TRUE_NOTES):
    """Share of maps solved after 1, 2, ... trials."""
    logs = [solve(w, strategy, true_notes, np.random.default_rng([i, 7])) for i, w in enumerate(worlds)]
    finished = np.array([len(log) if log[-1][0][-1] == GOAL else TRIALS + 1 for log in logs])
    return np.array([(finished <= k).mean() for k in range(1, TRIALS + 1)])


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
world = make_map(rng)
log = solve(world, STRATEGY, TRUE_NOTES, rng)
worlds = [make_map(np.random.default_rng([SEED, i])) for i in range(MAPS)]
curves = {s: solved_by_trial(worlds, s) for s in NAMES}
quality = np.linspace(0, 1, 6)
by_quality = [solved_by_trial(worlds, "reflect", q)[-1] for q in quality]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["trials", "notes"]], figsize=(9, 8),
                             height_ratios=[1.5, 1], layout="constrained")
walls, doors = world
walk, hit, notes = log[-1]
m = ax["map"]
for cells, color, name in [(walls, "0.5", "known wall"), (doors, "C7", "locked door (unknown to the agent)"),
                           (notes, "C3", "note: avoid this cell")]:
    if cells:
        r, c = np.array(sorted(cells)).T
        m.scatter(c, r, marker="s", s=420 if color != "C3" else 150, color=color,
                  alpha=0.35 if color == "C7" else 1, label=name)
for i, (way, _, _) in enumerate(log):
    r, c = np.array(way).T
    last = i == len(log) - 1
    m.plot(c, r, color=COLORS[STRATEGY], lw=3 if last else 1, alpha=1 if last else 0.4,
           label=f"trial {i + 1}" if last else None)
m.plot(*START[::-1], "ko", ms=9)
m.plot(*GOAL[::-1], "k*", ms=15)
m.set(title=f"{NAMES[STRATEGY]}: {'solved' if walk[-1] == GOAL else 'not solved'} after {len(log)} trials",
      xlim=(-0.5, COLS - 0.5), ylim=(ROWS - 0.5, -0.5), xticks=range(COLS), yticks=range(ROWS),
      aspect="equal")
m.set_xticklabels([chr(65 + i) for i in range(COLS)])
m.set_yticklabels(range(1, ROWS + 1))
m.grid(False)
m.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8, markerscale=0.5)
for s, y in curves.items():
    ax["trials"].plot(range(1, TRIALS + 1), y, color=COLORS[s], label=NAMES[s])
ax["trials"].set(title="maps solved so far", xlabel="trials", ylim=(0, 1))
ax["trials"].legend(fontsize=8)
ax["notes"].plot(quality, by_quality, "o-", color="C0", label="reflection")
for s in ["retry", "replan"]:
    ax["notes"].axhline(curves[s][-1], color=COLORS[s], ls="--", label=NAMES[s])
ax["notes"].set(title=f"solved after {TRIALS} trials", xlabel="share of true notes", ylim=(0, 1))

for i, (way, doors_hit, _) in enumerate(log, 1):
    result = "goal" if way[-1] == GOAL else f"stopped after {len(way) - 1} steps"
    print(f"trial {i:>2}: {result}, met {len(doors_hit)} locked door(s)")
print("\nshare of maps solved     1 trial   12 trials")
for s, y in curves.items():
    print(f"{NAMES[s]:<22}{y[0]:>9.0%}{y[-1]:>12.0%}")
plt.show()
