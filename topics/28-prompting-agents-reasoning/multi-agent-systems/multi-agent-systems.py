"""Multi-agent systems: sharing the work, or debating the answer.

A toy team (a lead and its workers) shares 12 parts of a task. A second toy lets several agents
answer the same question and convince each other. No language model is called.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import betabinom, binom

# --- knobs (same as on the page) ---------------------------------------
WORKERS = 4           # 1 = a single agent, up to 12
NEEDS_PREVIOUS = 0.1  # share of parts that need the result of the part before
REPORT_OK = 0.95      # share of results that survive the report to the lead
AGENTS = 5            # debate: number of agents (odd)
ROUNDS = 3            # debate: rounds
PERSUASION = 1.0      # debate: a right argument counts this many times
SIMILARITY = 0.2      # debate: correlation between the agents, above 0 and below 1
SEED = 2

PARTS = 12
BEST, LOSS, GUESS = 0.97, 0.03, 0.25          # success with an empty context, loss per earlier part, luck
PLAN, BRIEF, ORIENT, READ = 2, 0.5, 3, 1      # minutes of teamwork
ACCURACY = 0.65                               # debate: one agent alone


def split(workers):
    """Neighbouring parts stay together."""
    return np.array_split(np.arange(PARTS), workers)


def expected_quality(workers):
    """Expected share of right parts in the final answer (exact)."""
    total = 0
    for block in split(workers):
        previous = 1 if block[0] == 0 else GUESS            # a colleague is not finished yet: guess
        for c, _ in enumerate(block):
            previous = (BEST - LOSS * c) * (1 - NEEDS_PREVIOUS + NEEDS_PREVIOUS * previous)
            total += previous
    return total / PARTS * (REPORT_OK if workers > 1 else 1)


def schedule(minutes, workers):
    """Start of every worker, time of the last part, end, and the work of all agents together."""
    if workers == 1:
        return [0], minutes.sum(), minutes.sum(), minutes.sum()
    start = [PLAN + BRIEF * (i + 1) + ORIENT for i in range(workers)]
    last = max(s + minutes[b].sum() for s, b in zip(start, split(workers)))
    extra = PLAN + workers * (BRIEF + ORIENT + READ)
    return start, last, last + workers * READ, minutes.sum() + extra


def one_run(workers, rng):
    """Which parts are right, and which results get lost, in one random task."""
    right, needs = np.zeros(PARTS, bool), rng.random(PARTS) < NEEDS_PREVIOUS
    for block in split(workers):
        for c, j in enumerate(block):
            right[j] = rng.random() < BEST - LOSS * c
            if needs[j] and j > 0:
                right[j] &= right[j - 1] if c > 0 else rng.random() < GUESS
    lost = (rng.random(PARTS) > REPORT_OK) & (workers > 1)
    return right, lost


def first_votes(agents):
    """Number of right agents before they talk. They share the difficulty of the question."""
    s = 1 / SIMILARITY - 1
    return betabinom.pmf(np.arange(agents + 1), agents, ACCURACY * s, (1 - ACCURACY) * s)


def majority(p):
    """Chance that the majority is right (a tie counts half)."""
    n = len(p) - 1
    return p @ (np.sign(2 * np.arange(n + 1) - n) + 1) / 2


def debate(agents, rounds, persuasion):
    """Distribution of the number of right agents after every round (exact Markov chain)."""
    r = np.arange(agents + 1)
    convinced = persuasion * r / (persuasion * r + (agents - r))
    move = binom.pmf(r[None, :], agents, convinced[:, None])
    out = [first_votes(agents)]
    for _ in range(rounds):
        out.append(out[-1] @ move)
    return out


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
team = np.arange(1, PARTS + 1)
tasks = 4 * rng.uniform(0.5, 1.5, (300, PARTS))                  # 4 minutes per part on average
quality = np.array([expected_quality(w) for w in team])
time, work = np.array([[schedule(m, w)[2:] for m in tasks] for w in team]).mean(1).T

minutes = tasks[0]
right, lost = one_run(WORKERS, rng)
history = debate(AGENTS, ROUNDS, PERSUASION)
same_calls = majority(first_votes(AGENTS * (ROUNDS + 1)))

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8.5), layout="constrained")
top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.2, 1, 1])
ax = top.subplots()
starts, last, end, _ = schedule(minutes, WORKERS)
if WORKERS > 1:
    ax.barh(0, PLAN + BRIEF * WORKERS, color="C6", label="lead: plan, brief, merge")
    ax.barh(0, WORKERS * READ, left=last, color="C6")
    for i, s in enumerate(starts, 1):
        ax.barh(i, ORIENT, left=s - ORIENT, color="C3", label="orientation" if i == 1 else None)
for i, (s, block) in enumerate(zip(starts, split(WORKERS)), WORKERS > 1):
    for j in block:
        color = "C7" if not right[j] else "C1" if lost[j] else "C2"
        ax.barh(i, minutes[j], left=s, color=color, edgecolor="w")
        ax.text(s + minutes[j] / 2, i, j + 1, ha="center", va="center", color="w", weight="bold")
        s += minutes[j]
for color, name in [("C2", "part right"), ("C7", "part wrong"), ("C1", "right, lost in the report")]:
    ax.barh(0, 0, color=color, label=name)
names = ["lead"] * (WORKERS > 1) + [f"worker {w}" for w in team[:WORKERS]]
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.grid(False, axis="y")
ax.set(title="one random task", xlabel="minutes")
ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)

for a, y, title, color, limit in zip(middle.subplots(1, 3), [quality, time, work],
                                     ["right parts in the answer", "minutes until done", "minutes of work"],
                                     ["C2", "C0", "C1"], [1, 60, 120]):
    a.plot(team, y, "o-", ms=4, color=color)
    a.plot(WORKERS, y[WORKERS - 1], "o", ms=10, color=color, mec="k")
    a.axhline(y[0], color="0.5", ls="--", lw=1)
    a.set(title=title, xlabel="workers (dashed: single agent)", ylim=(0, limit))

rounds, sizes, powers = np.arange(ROUNDS + 1), np.arange(1, 12, 2), np.linspace(0.5, 4, 36)
panels = [("after each round", rounds, [majority(p) for p in history],
           [majority(first_votes(AGENTS * (t + 1))) for t in rounds]),
          ("agents", sizes, [majority(debate(n, ROUNDS, PERSUASION)[-1]) for n in sizes],
           [majority(first_votes(n * (ROUNDS + 1))) for n in sizes]),
          ("persuasive power of the right answer", powers,
           [majority(debate(AGENTS, ROUNDS, v)[-1]) for v in powers], np.full(36, same_calls))]
for a, (name, x, y, rival) in zip(bottom.subplots(1, 3, sharey=True), panels):
    a.plot(x, y, color="C0", label="debate, then vote")
    a.plot(x, rival, color="C1", label="plain vote, same calls")
    a.axhline(ACCURACY, color="0.5", ls="--", lw=1, label="single agent")
    a.set(xlabel=name, ylim=(0.4, 1))
bottom.axes[0].set_ylabel("right answers")
bottom.axes[0].legend(fontsize=8, loc="upper left")

print(f"right parts: team {quality[WORKERS - 1]:.1%}, single agent {quality[0]:.1%}")
print(f"minutes:     team {time[WORKERS - 1]:.1f}, single agent {time[0]:.1f}   "
      f"(fastest with {team[time.argmin()]} workers)")
print(f"work:        {work[WORKERS - 1] / work[0]:.2f} times that of a single agent")
print(f"debate:      vote before {majority(history[0]):.1%}, after {majority(history[-1]):.1%}")
print(f"plain vote of {AGENTS * (ROUNDS + 1)} answers: {same_calls:.1%}")
plt.show()
