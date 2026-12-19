"""Coding agents: edit, run the tests, read the failure, edit again.

Three small buggy programs have places where the token can be changed. A simulated model fills them in,
and the programs are really executed. How often is the result right, and how often only green?
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TASK = "search"     # "search", "leap", "overlap", or "file" (all three together)
VISIBLE_TESTS = 4   # per function, 1 to 12
SKILL = 0.6         # chance that the model writes the right token at a place
ATTEMPTS = 20
AGENTS = 600        # simulated agents per setting
SEED = 8

A7, A4 = [2, 3, 5, 7, 11, 13, 17], [1, 4, 6, 9]
# source code, tokens for every place (the right one first), the buggy start, test inputs
PROGRAMS = {
    "search": ("""def f(a, x):
    lo, hi = 0, {0}
    while lo {1} hi and tick():
        mid = (lo + hi) // 2
        if a[mid] == x: return mid
        if a[mid] {2} x: lo = {3}
        else: hi = {4}
    return {5}""",
               [["len(a) - 1", "len(a)"], ["<=", "<"], ["<", ">", "<="], ["mid + 1", "mid", "mid - 1"],
                ["mid - 1", "mid", "mid + 1"], ["-1", "lo", "0"]], [0, 1, 0, 1, 0, 0],
               [(A7, x) for x in (7, 3, 13, 4, 2, 17, 99)] + [([], 5)] + [(A7, x) for x in (5, 11, 0, 12)]
               + [(A4, x) for x in (1, 4, 6, 9, 5, 10)] + [([5], 5), ([5], 4), ([5], 6), ([1, 2], 2)]),
    "leap": ("def f(y): return (y % {0} == 0 {1} y % {2} {3} 0) {4} y % {5} == 0",
             [["4", "100", "400"], ["and", "or"], ["100", "4", "400"], ["!=", "=="], ["or", "and"],
              ["400", "100", "4"]], [0, 0, 2, 0, 1, 0],
             [(y,) for y in (2024, 2023, 2020, 2022, 1900, 2000, 2100, 2400, 1996, 2001, 1800, 1600, 2010,
                             1984, 2200, 2300, 2004, 1999, 2800, 2500, 1700, 2018)]),
    "overlap": ("def f(a0, a1, b0, b1): return {0} {1} {2} {3} {4} {5} {6}",
                [["a0", "a1"], ["<", "<=", ">", ">="], ["b1", "b0"], ["and", "or"], ["b0", "b1"],
                 ["<", "<=", ">", ">="], ["a1", "a0"]], [0, 1, 1, 0, 0, 0, 0],
                [tuple(map(int, t.split())) for t in (
                    "9 11 10 12,9 10 13 14,10 12 9 11,9 12 10 11,13 14 9 10,9 10 10 11,10 11 9 12,10 11 9 10,"
                    "9 10 9 10,8 12 8 9,8 12 11 12,8 9 8 12,11 12 8 12,1 2 3 4,3 4 1 2,1 3 2 4,2 4 1 3,"
                    "1 2 2 3,2 3 1 2,1 4 2 3,2 3 1 4,5 9 1 6").split(",")])}


class Clock:
    """Stops endless loops."""
    def __call__(self):
        self.left -= 1
        if self.left < 0:
            raise TimeoutError
        return True


tick, memory = Clock(), {}


def execute(name, tokens):
    """Build the program, run it on all test inputs and return the answers."""
    source, slots, _, inputs = PROGRAMS[name]
    space = {"tick": tick}
    exec(source.format(*(slot[t] for slot, t in zip(slots, tokens))), space)
    answers = []
    for x in inputs:
        tick.left = 40
        try:
            answers.append(space["f"](*x))
        except (IndexError, TimeoutError) as error:
            answers.append(type(error).__name__)
    return answers


def results(name, tokens):
    """Which tests pass? The right program has token 0 at every place."""
    key = (name, *tokens)
    if key not in memory:
        truth = execute(name, [0] * len(tokens))
        memory[key] = [type(a) is type(b) and a == b for a, b in zip(execute(name, tokens), truth)]
    return memory[key]


def write(name, old, rng):
    """The simulated model writes a whole function: the right token, the old one, or any."""
    return [0 if rng.random() < SKILL else o if rng.random() < 0.5 else int(rng.random() * len(slot))
            for o, slot in zip(old, PROGRAMS[name][1])]


def repair(name, old, test, stuck, rng):
    """Change one place that could turn the failing test green. If stuck, write the function anew.
    Returns the new tokens and whether the function was written anew."""
    slots, options = PROGRAMS[name][1], []
    for i, slot in enumerate(slots):
        others = [old[:i] + [v] + old[i + 1:] for v in range(len(slot)) if v != old[i]]
        if any(results(name, o)[test] for o in others):
            options.append(i)
    if not options or stuck:
        return write(name, old, rng), True
    i = options[int(rng.random() * len(options))]
    wrong = [v for v in range(len(slots[i])) if v != old[i]]
    new = 0 if old[i] != 0 and rng.random() < SKILL else wrong[int(rng.random() * len(wrong))]
    return old[:i] + [new] + old[i + 1:], False


def agent(names, way, visible, rng):
    """way: "once", "again" or "repair". Returns attempts used, green?, right?, and the test results."""
    best = {n: PROGRAMS[n][2] for n in names}

    def score(program):
        return sum(sum(results(n, p)[:visible]) for n, p in program.items())

    full, log, no_progress = visible * len(names), [best], 0
    for attempt in range(1, ATTEMPTS + 1):
        if way != "repair" or attempt == 1:
            new = {n: write(n, PROGRAMS[n][2], rng) for n in names}
        else:                                                 # the first failing test says where to look
            _, name = min((results(n, p)[:visible].index(False), n) for n, p in best.items()
                          if not all(results(n, p)[:visible]))
            test = results(name, best[name])[:visible].index(False)
            tokens, anew = repair(name, best[name], test, no_progress >= 3, rng)
            new, no_progress = best | {name: tokens}, 0 if anew else no_progress
        log.append(new)
        better = score(new) - score(best)
        no_progress = 0 if better > 0 else no_progress + 1
        if better >= 0 or way == "once":
            best = new
        if way == "once" or score(best) == full:
            break
    right = all(all(results(n, p)) for n, p in best.items())
    return attempt, score(best) == full, right, log


def shares(way, visible, agents=AGENTS):
    """Share of agents that are green, and really right, after 1, 2, ... attempts."""
    runs = [agent(names, way, visible, np.random.default_rng([SEED, i]))[:3] for i in range(agents)]
    used, green, right = np.array(runs).T
    k = np.arange(1, ATTEMPTS + 1)[:, None]
    done = (used <= k) & ((green == 1) | (way == "once"))
    return (done & (green == 1)).mean(1), (done & (right == 1)).mean(1)


# --- compute ------------------------------------------------------------
names = list(PROGRAMS) if TASK == "file" else [TASK]
WAYS = {"once": ("write once", "C1"), "again": ("new attempts until green", "C6"),
        "repair": ("read failure, repair", "C0")}
curves = {w: shares(w, VISIBLE_TESTS) for w in WAYS}
test_counts = [1, 2, 3, 4, 5, 6, 8, 10, 12]
by_tests = {w: np.array([[c[-1] for c in shares(w, v, AGENTS // 3)] for v in test_counts]) for w in WAYS}
_, green, right, log = agent(names, "repair", VISIBLE_TESTS, np.random.default_rng(SEED))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tests", "tests"], ["k", "v"]], figsize=(9, 6.5), layout="constrained",
                             height_ratios=[1, 1.5])
grid = np.array([[r for n in names for r in results(n, p[n])] for p in log], float)
ax["tests"].imshow(grid, cmap="RdYlGn", vmin=-0.2, vmax=1.2, aspect="auto")
for i in range(len(names)):
    ax["tests"].axvspan(22 * i - 0.5, 22 * i + VISIBLE_TESTS - 0.5, fill=False, ec="k", lw=2)
ax["tests"].set(title=f"one repairing agent, {'right' if right else 'not right'} (green: passes; frame: visible)",
                yticks=range(len(log)), xticks=range(0, grid.shape[1], 5), xlabel="number of the test")
ax["tests"].set_yticklabels(["start"] + [f"attempt {i}" for i in range(1, len(log))])
ax["tests"].grid(False)
for way, (label, color) in WAYS.items():
    for key, x, (g, r) in [("k", np.arange(1, ATTEMPTS + 1), curves[way]),
                           ("v", test_counts, by_tests[way].T)]:
        ax[key].plot(x, r, color=color, lw=2.2, label=label)
        if way != "once":
            ax[key].plot(x, g, color=color, lw=1.2, ls="--")
ax["k"].set_xticks(range(0, ATTEMPTS + 1, 5))
ax["k"].set(title=f"{VISIBLE_TESTS} visible tests per function", xlabel="attempts", ylim=(0, 1.02))
ax["v"].set(title=f"after {ATTEMPTS} attempts", xlabel="visible tests per function", ylim=(0, 1.02))
ax["k"].set_ylabel("solid: really right, dashed: tests green")
ax["v"].legend(loc="lower right")

print(f"task: {TASK}, {VISIBLE_TESTS} visible tests per function, skill {SKILL:.0%}")
print(f"{'':<28}green   really right")
for way, (label, _) in WAYS.items():
    print(f"{label:<26}{curves[way][0][-1]:>7.0%}{curves[way][1][-1]:>12.0%}")
result = "right" if right else "green but wrong" if green else "gave up"
print(f"the agent in the picture: {len(log) - 1} attempts, {result}")
plt.show()
