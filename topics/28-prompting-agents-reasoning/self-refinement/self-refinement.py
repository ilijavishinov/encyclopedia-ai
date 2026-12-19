"""Self-refinement: does it help when a model criticises and repairs its own answer?

The task is to colour a map with three colours. A critic with missed mistakes and false alarms asks for
repairs, round after round. What counts is the balance: wrong maps repaired against right maps spoiled.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOTICED = 0.7             # chance that the critic sees a real conflict
FALSE_ALARM = 0.06        # chance that it complains about a border that is fine
STOP_WHEN_SATISFIED = True
CARELESS = 0.06           # chance that the first draft picks a colour without looking
ROUNDS = 12
MAPS = 600
SEED = 6

REGIONS = 11
rng = np.random.default_rng(SEED)


def make_map():
    """Neighbour lists and borders of a random map that three colours are enough for."""
    points = []
    while len(points) < REGIONS:
        new = rng.uniform([0.1, 0.08], [1.7, 0.92])
        if all(np.hypot(*(new - old)) > 0.27 for old in points):
            points.append(new)
        elif rng.random() < 0.002:
            points = []                                  # stuck: start again
    points = np.array(sorted(points, key=lambda p: p[0]))
    key = rng.permutation(np.arange(REGIONS) % 3)        # hidden solution
    side = lambda a, b, c: np.sign(np.linalg.det(np.array([points[b] - points[a], points[c] - points[a]])))
    pairs = [(np.hypot(*(points[i] - points[j])), i, j) for i in range(REGIONS) for j in range(i)]
    borders = []
    for length, i, j in sorted(pairs):
        crosses = any(len({i, j, a, b}) == 4 and side(i, j, a) != side(i, j, b)
                      and side(a, b, i) != side(a, b, j) for a, b in borders)
        if length < 0.6 and key[i] != key[j] and not crosses:
            borders.append((i, j))
    neighbours = [[b if a == i else a for a, b in borders if i in (a, b)] for i in range(REGIONS)]
    return neighbours, np.array(borders)


def draft(neighbours):
    """Colour from left to right; avoid the colours of the neighbours if possible."""
    colours = np.full(REGIONS, -1)
    for i, near in enumerate(neighbours):
        free = [c for c in range(3) if c not in colours[near]]
        colours[i] = rng.choice(free) if free and rng.random() > CARELESS else rng.integers(3)
    return colours


def repair(colours, neighbours, complaints):
    """One side of each criticised border gets the other colour that disturbs its neighbours least."""
    colours = colours.copy()
    for border in complaints:
        i = rng.choice(border)
        cost = [(colours[neighbours[i]] == c).sum() + 0.5 * rng.random() for c in range(3)]
        cost[colours[i]] = np.inf
        colours[i] = np.argmin(cost)
    return colours


def refine(first, neighbours, borders, noticed, false_alarm, stop):
    """Right or wrong after every round, and whether the critic was satisfied in the end."""
    colours, right, done = first, [], False
    for _ in range(ROUNDS + 1):
        conflict = colours[borders[:, 0]] == colours[borders[:, 1]]
        right.append(not conflict.any())
        complains = rng.random(len(borders)) < np.where(conflict, noticed, false_alarm)
        done = done or (stop and not complains.any())
        if not done:
            colours = repair(colours, neighbours, borders[complains])
    return right, done


# --- compute ------------------------------------------------------------
maps = [make_map() for _ in range(MAPS)]
drafts = [draft(neighbours) for neighbours, _ in maps]
critics = {"the model criticises itself": (NOTICED, FALSE_ALARM, STOP_WHEN_SATISFIED),
           "never stops looking": (NOTICED, FALSE_ALARM, False),
           "external checker": (1, 0, True)}
curves, flows, trust = {}, {}, np.nan
for name, (d, f, stop) in critics.items():
    runs = [refine(c, *m, d, f, stop) for c, m in zip(drafts, maps)]
    right = np.array([r for r, _ in runs])
    before, after = right[:, :-1], right[:, 1:]
    g = after[~before].mean() if (~before).any() else 0      # wrong answers that get repaired, per round
    b = (~after[before]).mean() if before.any() else 0       # right answers that get spoiled, per round
    curves[name], flows[name] = right.mean(0), (g, b)
    finished = np.array([done for _, done in runs])
    if name.startswith("the model") and finished.any():
        trust = right[finished, -1].mean()
g, b = flows["never stops looking"]
balance = g / (g + b) if g + b else np.nan
prediction = [curves["never stops looking"][0]]
for _ in range(ROUNDS):
    prediction.append(prediction[-1] * (1 - b) + (1 - prediction[-1]) * g)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for (name, curve), color in zip(curves.items(), ("C0", "C1", "C2")):
    ax[0].plot(curve, "o-", ms=4, color=color, label=name)
ax[0].plot(prediction, "--", color="C1", alpha=0.6, label="its formula with g and b")
ax[0].axhline(curves["external checker"][0], color="0.5", ls=":", label="first draft, no critique")
ax[0].set(title="is criticism worth it?", xlabel="rounds of critique and repair", ylabel="right maps",
          ylim=(0, 1.05))
ax[0].legend(fontsize=8)

alarm = np.linspace(0, 0.2, 100)
size = np.mean([len(borders) for _, borders in maps])
for places, color in ((5, "C2"), (round(size), "C0"), (50, "C7")):
    ax[1].plot(alarm, 1 - (1 - alarm) ** places, color=color, label=f"{places} places to check")
ax[1].axvline(FALSE_ALARM, color="0.5", ls=":")
ax[1].set(title="one false alarm is enough to reject a right answer", xlabel="false alarm per place",
          ylabel="right answers rejected", ylim=(0, 1.05))
ax[1].legend()

print(f"critic: notices {NOTICED:.0%} of the conflicts, {FALSE_ALARM:.0%} false alarms per border")
print(f"{'':<30}{'draft':>7}{'round 1':>9}{f'round {ROUNDS}':>10}{'g':>7}{'b':>7}")
for name, c in curves.items():
    print(f"{name:<30}{c[0]:>7.0%}{c[1]:>9.0%}{c[-1]:>10.0%}{flows[name][0]:>7.0%}{flows[name][1]:>7.0%}")
print(f"balance point g / (g + b), never stopping: {balance:.0%}")
print(f"right, when the model says 'done':         {trust:.0%}")
plt.show()
