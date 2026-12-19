"""Offline RL: learning from logs.

Writes a log of mediocre trips through a small grid world, then learns a policy
from the log alone with four methods and compares what each one believes it will
earn with what it really earns.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHOW = "naive"        # method drawn on the map: bc, naive, cql, iql
TRIPS = 60            # trips in the log
RANDOM_STEPS = 0.1    # share of random steps in the log
WRONG_GUESSES = 0.5   # size of the made-up values of actions nobody tried
CQL_ALPHA = 0.1       # 0 = no caution
IQL_TAU = 0.9         # 0.5 = average logged action, near 1 = best logged action
SEED = 1
LOGS = 12             # number of different logs to average over

MAP = ["S.......", "........", "..PPPP..", "........", "...##...", ".......G"]
GAMMA, SLIP, STEP_REWARD, SWEEPS = 0.95, 0.1, -0.02, 200
NAMES = {"bc": "behaviour\ncloning", "naive": "Q-learning\non the log", "cql": "CQL", "iql": "IQL"}

# --- the world ----------------------------------------------------------
ROWS, COLS = len(MAP), len(MAP[0])
kind = np.array([c for row in MAP for c in row])
n, START, GOAL = len(kind), 0, len(kind) - 1
end = np.select([kind == "G", kind == "P"], [1.0, -1.0], 0.0)      # reward for arriving
terminal, free = end != 0, kind != "#"
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]                        # up, right, down, left


def move(s, a):
    r, c = s // COLS + MOVES[a][0], s % COLS + MOVES[a][1]
    inside = 0 <= r < ROWS and 0 <= c < COLS and free[r * COLS + c]
    return r * COLS + c if inside else s


NEXT = np.array([[move(s, a) for a in range(4)] for s in range(n)])
P = np.zeros((n, 4, n))                                            # P[s, a, s'] with a little slipping
for s in range(n):
    for a in range(4):
        for b, p in [(a, 1 - SLIP), ((a + 1) % 4, SLIP / 2), ((a + 3) % 4, SLIP / 2)]:
            P[s, a, NEXT[s, b]] += p
REWARD = STEP_REWARD + P @ end


def true_value(policy):
    """Expected return from the start when following policy[s, a], solved exactly."""
    T = np.einsum("sa,sat->st", policy, P)
    T[:, terminal] = 0
    return np.linalg.solve(np.eye(n) - GAMMA * T, (policy * REWARD).sum(1))[START]


def distances(target):
    """Number of steps from every cell to the target, walking around the pits."""
    d, queue = np.full(n, 999), [target]
    d[target] = 0
    for s in queue:
        for t in NEXT[s]:
            if d[t] == 999 and kind[t] != "P":
                d[t] = d[s] + 1
                queue.append(t)
    return d


DIST = np.array([distances(t) for t in range(n)])


def write_log(rng):
    """Half of the trips go straight to the goal, the others pass through a random cell first."""
    log, returns = [], []
    for _ in range(TRIPS):
        s, g, t = START, 0.0, 0
        via = GOAL if rng.random() < 0.5 else rng.choice(np.flatnonzero(free & ~terminal))
        while t < 60 and not terminal[s]:
            via = GOAL if s == via else via
            good = [a for a in range(4) if DIST[via, NEXT[s, a]] < DIST[via, s]]
            a = rng.integers(4) if not good or rng.random() < RANDOM_STEPS else rng.choice(good)
            s2 = rng.choice(n, p=P[s, a])
            r = STEP_REWARD + end[s2]
            log.append((s, a, r, s2))
            g, s, t = g + GAMMA**t * r, s2, t + 1
        returns.append(g)
    return log, np.mean(returns)


def learn(method, log, guesses):
    """Returns (values V, policy, belief at the start). Uses nothing but the log."""
    count, reward = np.zeros((n, 4, n)), np.zeros((n, 4))
    for s, a, r, s2 in log:
        count[s, a, s2] += 1
        reward[s, a] += r
    tried = count.sum(2)
    seen, visits = tried > 0, tried.sum(1, keepdims=True)
    reward, P_log = reward / np.maximum(tried, 1), count / np.maximum(tried, 1)[..., None]
    habit = np.where(visits > 0, tried / np.maximum(visits, 1), 0.25)   # how the log behaves
    visited = visits[:, 0] > 0

    Q = guesses.copy()
    V = np.zeros(n) if method in ("iql", "bc") else Q.max(1)
    for _ in range(SWEEPS if method != "bc" else 400):
        target = reward + GAMMA * P_log @ np.where(terminal, 0, V)
        if method == "cql":
            soft = np.exp((Q - Q.max(1, keepdims=True)) / 0.05)
            soft /= soft.sum(1, keepdims=True)
            gradient = CQL_ALPHA * (soft - habit) + habit * (Q - target)
            Q = np.where(visits > 0, Q - 0.7 * gradient, Q)
        else:
            Q = np.where(seen, target, Q)              # unseen actions keep their made-up value
        if method in ("naive", "cql"):
            V = Q.max(1)                               # the maximum also looks at unseen actions
        elif method == "bc":
            V = np.where(visited, (habit * np.where(seen, Q, 0)).sum(1), 0)
        else:                                          # IQL: expectile of the logged actions only
            for _ in range(4):
                w = habit * seen * np.where(Q > V[:, None], IQL_TAU, 1 - IQL_TAU)
                V = np.where(visited, (w * Q).sum(1) / np.maximum(w.sum(1), 1e-12), V)
    if method == "bc":
        policy = habit
    elif method == "iql":
        best = np.where(seen, Q, -np.inf).max(1, keepdims=True, initial=-99)
        policy = np.where(seen, habit * np.exp(20 * np.minimum(Q - best, 0)), 0)
        policy = np.where(visits > 0, policy / np.maximum(policy.sum(1, keepdims=True), 1e-12), 0.25)
    else:
        policy = np.eye(4)[Q.argmax(1)]
    return V, policy, V[START], tried


# --- compute ------------------------------------------------------------
V = np.zeros(n)
for _ in range(300):                                   # value iteration on the real world
    V = (REWARD + GAMMA * P @ np.where(terminal, 0, V)).max(1)
best_possible = V[START]

results, log_average, shown = {m: [] for m in NAMES}, [], None
for i in range(LOGS):
    rng = np.random.default_rng([SEED, i])
    log, average = write_log(rng)
    guesses = WRONG_GUESSES * rng.normal(size=(n, 4))
    log_average.append(average)
    for m in NAMES:
        values, policy, belief, tried = learn(m, log, guesses)
        results[m].append((belief, true_value(policy)))
        if i == 0 and m == SHOW:
            shown = values, policy, tried

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.35, 1], layout="constrained")
values, policy, tried = shown
picture = np.where(terminal, end, values).reshape(ROWS, COLS)
picture[~free.reshape(ROWS, COLS)] = np.nan
left.imshow(picture, cmap="RdBu", vmin=-1.2, vmax=1.2, alpha=0.6)
for s in np.flatnonzero(free & ~terminal):
    r, c = divmod(s, COLS)
    for a, (dr, dc) in enumerate(MOVES):
        if tried[s, a]:
            left.plot(c + 0.42 * dc, r + 0.42 * dr, "o", color="C1", ms=min(7, 1.5 + 0.6 * tried[s, a]**0.5))
        if policy[s, a] > 0.05 and tried[s].sum():
            blind = tried[s, a] == 0                   # the policy picks a move that nobody ever tried
            left.annotate("", (c + 0.36 * dc * policy[s, a], r + 0.36 * dr * policy[s, a]), (c - 0.1 * dc, r - 0.1 * dr),
                          arrowprops={"arrowstyle": "->", "color": "C7" if blind else "k", "lw": 1.6})
for s in np.flatnonzero(terminal):
    left.text(s % COLS, s // COLS, "goal" if end[s] > 0 else "pit", ha="center", va="center", color="w", weight="bold")
left.grid(False)
left.set(title=f"{NAMES[SHOW]}".replace("\n", " ") + ": believed value, policy\n(orange: logged moves, red: never tried)",
         xticks=[], yticks=[])

for i, m in enumerate(NAMES):
    for j, (color, label) in enumerate([("C3", "what it believes"), ("C0", "what it really earns")]):
        x, y = i + 0.4 * j - 0.2, np.array(results[m])[:, j]
        right.bar(x, y.mean(), 0.36, color=color, alpha=0.45, label=label if i == 0 else None)
        right.plot(x + np.linspace(-0.12, 0.12, LOGS), y, ".", color=color, ms=5)
right.axhline(best_possible, color="k", ls="--", lw=1.2, label="best possible")
right.set_xticks(range(4), NAMES.values())
right.set(title=f"value at the start, {LOGS} logs", ylabel="expected return")
right.legend(loc="upper right")

print(f"best possible {best_possible:.2f}, average trip in the logs {np.mean(log_average):.2f}")
print(f"{'method':<24}{'believes':>9}{'earns':>8}")
for m, name in NAMES.items():
    belief, real = np.mean(results[m], 0)
    print(f"{name.replace(chr(10), ' '):<24}{belief:>9.2f}{real:>8.2f}")
plt.show()
