"""Decision transformers: RL as sequence modelling.

Learns P(action | place, return still wanted) from logged walks around a lake, asks
it for every return and compares with value learning on the same log. The state is
fully visible, so a table of similar logged steps takes the place of the transformer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOG = "whole"          # whole: complete trips, half: nobody walks the whole south bank, luck: daring jumpers
ASK_FOR = 21           # return we ask for
TRIPS = 300            # trips in the log
PURPOSEFUL = 0.6       # chance that a walker makes a sensible step
ICE_HOLDS = 0.3        # only used with LOG = "luck"
SEED = 1
STEPS, PRIZE = 30, 30  # longest trip; reward at the goal (every step costs 1)

LAKE = ["........", "..~~~~..", "..~~~~..", "..~~~~..", "........"]
ROWS, COLS = len(LAKE), len(LAKE[0])
START, GOAL, AT_ICE, BEYOND_ICE, BROKE = (3, 0), (3, 7), (3, 1), (3, 6), None
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS) if LAKE[r][c] == "."]


def step(s, a):
    t = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
    return t if t in CELLS else s


def move(s, a, rng):
    """One real step, with the ice."""
    if LOG == "luck" and s == AT_ICE and a == 1:
        return BEYOND_ICE if rng.random() < ICE_HOLDS else BROKE
    return step(s, a)


def distances(blocked):
    """Steps to the goal when one cell is closed, so that only one bank is open."""
    d, queue = {GOAL: 0}, [GOAL]
    for s in queue:
        for t in [step(s, a) for a in range(4)]:
            if t not in d and t != blocked:
                d[t] = d[s] + 1
                queue.append(t)
    return {s: d.get(s, 99) for s in CELLS}


def make_log(rng):
    """Half-random walkers. A trip is a list of (place, action), its end and its return."""
    north, south, trips = distances((4, 3)), distances((0, 3)), []
    for i in range(TRIPS):
        late = LOG == "half" and i % 3 == 0             # starts in the middle of the south bank
        d = south if late or rng.random() < 0.5 else north
        daring = LOG == "luck" and rng.random() < 0.2
        s, steps = (4, 3) if late else START, []
        while len(steps) < STEPS and s not in (GOAL, BROKE):
            if daring and s in (START, AT_ICE):
                a = 1
            elif rng.random() < PURPOSEFUL:
                a = int(rng.choice([a for a in range(4) if d[step(s, a)] < d[s]]))
            else:
                a = int(rng.integers(4))
            steps.append((s, a))
            s = move(s, a, rng)
            if LOG == "half" and not late and s == (4, 4):
                break                                   # gives up halfway along the south bank
        trips.append((steps, s, PRIZE * (s == GOAL) - len(steps), late))
    return trips


def policy(examples, s, want, width=0.5):
    """Copy the logged steps in this place whose return-to-go is closest to what we want."""
    if not examples[s]:
        return np.full(4, 0.25)
    actions, to_go = np.array(examples[s]).T
    gap = (to_go - want) ** 2
    weight = np.exp((gap.min() - gap) / (2 * width**2))
    return np.bincount(actions, weight, minlength=4) / weight.sum()


def walk(choose, rng):
    """Follow choose(place, steps so far) from the start. Returns path and return."""
    path = [START]
    while len(path) <= STEPS and path[-1] not in (GOAL, BROKE):
        path.append(move(path[-1], choose(path[-1], len(path) - 1), rng))
    return path, PRIZE * (path[-1] == GOAL) - (len(path) - 1)


def value_learning(trips):
    """Value iteration on the outcomes counted in the log, tried actions only."""
    outcomes = {}
    for steps, end, _, _ in trips:
        places = [s for s, _ in steps[1:]] + [end]
        for (s, a), t in zip(steps, places):
            outcomes.setdefault(s, {}).setdefault(a, []).append(t)
    V = {s: 0.0 for s in CELLS} | {GOAL: PRIZE, BROKE: 0.0}
    for _ in range(40):
        Q = {s: {a: np.mean([V[t] for t in ts]) - 1 for a, ts in by_action.items()}
             for s, by_action in outcomes.items()}
        V.update({s: max(q.values()) for s, q in Q.items()})
    return {s: max(q, key=q.get) for s, q in Q.items()}


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
trips = make_log(rng)
examples = {s: [] for s in CELLS}
for steps, _, total, _ in trips:
    for t, (s, a) in enumerate(steps):
        examples[s].append((a, total + t))              # return-to-go: t steps are already paid

requests, got, cache = np.arange(28), [], {}


def model(want):
    """Policy for one request. After each step (reward -1) it wants 1 more from the rest."""
    def choose(s, t):
        if (s, want + t) not in cache:
            cache[s, want + t] = policy(examples, s, want + t)
        return int(np.searchsorted(cache[s, want + t].cumsum(), rng.random()).clip(0, 3))
    return choose


for want in requests:
    got.append(np.mean([walk(model(want), rng)[1] for _ in range(150)]))
best_action = value_learning(trips)
value_return = np.mean([walk(lambda s, t: best_action[s], rng)[1] for _ in range(400)])
from_start = np.array([total for _, _, total, late in trips if not late])

# --- draw ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
ax1.imshow([[c == "~" for c in row] for row in LAKE], cmap="Blues", vmin=0, vmax=2.5)
if LOG == "luck":
    ax1.fill_between([1.5, 5.5], 2.5, 3.5, color="white", alpha=0.6)
    ax1.text(3.5, 2.2, f"thin ice below: holds {ICE_HOLDS:.0%}", ha="center")


def draw_path(path, k, **style):
    path = np.array([s for s in path if s is not BROKE])
    ax1.plot(path[:, 1] + 0.28 * np.sin(2.4 * k + 1), path[:, 0] + 0.28 * np.cos(1.7 * k), **style)


for k, (steps, end, _, _) in enumerate(trips[:40]):
    draw_path([s for s, _ in steps] + [end], k, color="0.4", lw=0.8, alpha=0.35)
for k in range(12):
    draw_path(walk(model(ASK_FOR), rng)[0], k, color="C1", lw=1.8, alpha=0.7)
for (r, c), label in [(START, "start"), (GOAL, "goal")]:
    ax1.text(c, r, label, ha="center", va="center", weight="bold")
ax1.grid(False)
ax1.set(xticks=[], yticks=[], title=f"grey: log, orange: 12 trips of the model, asked for {ASK_FOR}")
ax2.plot(requests, requests, "k:", lw=1.2, label="gets exactly what we ask")
ax2.axhline(value_return, color="C2", ls="--", label="value learning on the same log")
ax2.plot(requests, got, "o-", color="C1", ms=4, lw=2.2, label="return-conditioned model")
ax2.plot(ASK_FOR, got[ASK_FOR], "o", mfc="none", mec="C0", ms=14, mew=2)
share = [np.mean(from_start == r) for r in requests]
ax2.bar(requests, 100 * np.array(share), bottom=-31, color="0.75", label="how often the log has this return")
ax2.set(xlabel="return we ask for", ylabel="average return we get", ylim=(-31, 30))
ax2.legend(loc="center right", bbox_to_anchor=(1, 0.36))

print(f"average / best trip in the log   {from_start.mean():.1f} / {from_start.max()}")
print(f"asked for {ASK_FOR}, got                {got[ASK_FOR]:.1f}")
print(f"best request                     {np.argmax(got)} -> {max(got):.1f}")
print(f"asking for the most (27)         {got[27]:.1f}")
print(f"value learning                   {value_return:.1f}")
plt.show()
