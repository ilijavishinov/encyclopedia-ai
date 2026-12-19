"""Hierarchical RL & options: four rooms.

An agent may use skills ("walk to a doorway") next to single steps. Compares how
fast planning and Q-learning work with and without these longer actions.
"""
import random                                           # faster than NumPy for single numbers

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SKILLS = "doors"       # doors (useful) or corners (useless)
SINGLE_STEPS = True    # may the skilled agent also use single steps?
GOAL = (9, 9)          # row, column; (7, 9) is a doorway, (11, 11) a far corner
SWEEPS = 3             # planning sweeps shown on the maps
ASTRAY = 0.2           # chance that a step goes in a wrong direction
RUNS, EPISODES = 12, 40
SEED = 1

MAP = ["#############", "#.....#.....#", "#.....#.....#", "#...........#", "#.....#.....#", "#.....#.....#",
       "##.####.....#", "#.....###.###", "#.....#.....#", "#.....#.....#", "#...........#", "#.....#.....#",
       "#############"]
GAMMA, ALPHA, EPSILON, MAX_STEPS = 0.9, 0.25, 0.1, 2000
N = 13
wall = np.array([c == "#" for row in MAP for c in row])
MOVES = [-N, 1, N, -1]                                  # up, right, down, left


def cell(r, c):
    return r * N + c


START, goal = cell(1, 1), cell(*GOAL)
NEXT = [[s if wall[s] or wall[s + m] else s + m for m in MOVES] if not wall[s] else [s] * 4 for s in range(N * N)]
DOORS = {"north": cell(3, 6), "west": cell(6, 2), "east": cell(7, 9), "south": cell(10, 6)}
room_of = {s: (0 if s // N < 6 else 1) if s % N < 6 else (2 if s // N < 7 else 3)
           for s in range(N * N) if not wall[s] and s not in DOORS.values()}
ROOM_DOORS = [("north", "west"), ("west", "south"), ("north", "east"), ("south", "east")]
CORNERS = [cell(1, 1), cell(11, 1), cell(1, 11), cell(11, 11)]


def make_skill(room, target):
    """The shortest way to the target inside one room (with its doorways): {cell: move}."""
    area = {s for s, k in room_of.items() if k == room} | {DOORS[d] for d in ROOM_DOORS[room]}
    distance, queue = {target: 0}, [target]
    for t in queue:                                     # search backwards from the target
        for s in NEXT[t]:
            if s in area and s not in distance:
                distance[s] = distance[t] + 1
                queue.append(s)
    moves = {s: next(a for a in range(4) if distance.get(NEXT[s][a]) == d - 1) for s, d in distance.items() if d}
    return moves, target


if SKILLS == "doors":
    skills = [make_skill(k, DOORS[d]) for k in range(4) for d in ROOM_DOORS[k]]
else:
    skills = [make_skill(k, CORNERS[k]) for k in range(4)]


# --- planning: value iteration in which a skill counts as one action ----
def expected(value_of_landing, s, a):
    total = (1 - ASTRAY) * value_of_landing(NEXT[s][a])
    return total + sum(ASTRAY / 3 * value_of_landing(NEXT[s][b]) for b in range(4) if b != a)


def plan(single_steps, skills, sweeps=60):
    V, history = np.zeros(N * N), []
    cells = [s for s in range(N * N) if not wall[s] and s != goal]
    for _ in range(sweeps + 1):
        history.append(V)
        new = np.zeros(N * N)
        if single_steps:
            for s in cells:
                new[s] = max(expected(lambda j: 1 if j == goal else GAMMA * V[j], s, a) for a in range(4))
        for moves, _ in skills:
            inside = {s: 0.0 for s in moves}            # value of being in s while the skill is running
            for _ in range(40):
                change = 0
                for s, a in moves.items():
                    if s == goal:
                        continue
                    v = expected(lambda j: 1 if j == goal else GAMMA * inside.get(j, V[j]), s, a)
                    change, inside[s] = max(change, abs(v - inside[s])), v
                if change < 1e-5:
                    break
            for s, v in inside.items():
                new[s] = max(new[s], v)
        new[goal] = 0
        V = new
    return history


# --- learning: Q-learning over single steps and skills ------------------
def learn(single_steps, skills, rng):
    """Average number of steps to the goal in every episode."""
    choices = [list(range(4)) if single_steps else [] for _ in range(N * N)]
    for i, (moves, _) in enumerate(skills):
        for s in moves:
            choices[s].append(4 + i)
    choices = [c or [0, 1, 2, 3] for c in choices]
    steps = np.zeros(EPISODES)

    def walk(s, a):
        if rng.random() < ASTRAY:
            a = (a + 1 + int(3 * rng.random())) % 4
        return NEXT[s][a]

    for _ in range(RUNS):
        Q = [{o: 0.0 for o in c} for c in choices]
        for episode in range(EPISODES):
            s, n = START, 0
            while s != goal and n < MAX_STEPS:
                if rng.random() < EPSILON:
                    o = choices[s][int(len(choices[s]) * rng.random())]
                else:
                    o = max(Q[s], key=lambda x: Q[s][x] + 1e-9 * rng.random())
                if o < 4:
                    end, k = walk(s, o), 1
                else:                                   # run the skill until it stops
                    end, k, moves = s, 0, skills[o - 4][0]
                    while end in moves and end != goal and n + k < MAX_STEPS:
                        end, k = walk(end, moves[end]), k + 1
                target = GAMMA**(k - 1) if end == goal else GAMMA**k * max(Q[end].values())
                Q[s][o] += ALPHA * (target - Q[s][o])
                s, n = end, n + k
            steps[episode] += n / RUNS
    return steps


# --- compute ------------------------------------------------------------
agents = {"single steps": (True, []), "with skills": (SINGLE_STEPS, skills)}
plans = {name: plan(*a) for name, a in agents.items()}
curves = {name: learn(*a, random.Random(SEED)) for name, a in agents.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 4), width_ratios=[1, 1, 1.35], layout="constrained")
for a, (name, history) in zip(ax, plans.items()):
    picture = np.where(wall, np.nan, history[SWEEPS]).reshape(N, N)
    a.set_facecolor("0.55")
    a.imshow(picture, cmap="Blues", vmin=0, vmax=1)
    a.text(1, 1, "S", ha="center", va="center", weight="bold")
    a.text(GOAL[1], GOAL[0], "G", ha="center", va="center", weight="bold", color="C2", size=14)
    if name == "with skills":
        for _, t in skills:
            a.plot(t % N, t // N, "s", mfc="none", mec="C3", mew=2, ms=11)
    a.grid(False)
    a.set(title=f"{name}: value after {SWEEPS} sweeps", xticks=[], yticks=[])
for (name, curve), color in zip(curves.items(), ["C6", "C3"]):
    ax[2].semilogy(np.arange(1, EPISODES + 1), curve, color=color, lw=2, label=name)
ax[2].set(title=f"Q-learning, mean of {RUNS} runs", xlabel="episode", ylabel="steps to the goal")
ax[2].legend()

print(f"{'':<36}{'single steps':>13}{'with skills':>13}")
first = [next((k for k, V in enumerate(h) if V[START] > 1e-3), "never") for h in plans.values()]
print(f"{'sweeps until the start knows the goal':<37}{first[0]:>12}{first[1]:>13}")
print(f"{'final value of the start':<37}" + "".join(f"{h[-1][START]:>12.3f} " for h in plans.values()))
print(f"{'steps in the first episode':<37}" + "".join(f"{c[0]:>12.0f} " for c in curves.values()))
print(f"{'steps in the last 10 episodes':<37}" + "".join(f"{c[-10:].mean():>12.0f} " for c in curves.values()))
plt.show()
