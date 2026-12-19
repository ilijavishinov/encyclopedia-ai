"""POMDPs: acting without seeing the state (the tiger problem).

Plans exactly with alpha vectors: every plan is a straight line over the belief.
Then plays an episode and compares the plan with QMDP and with a player without memory.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EARS_RIGHT = 0.85      # how often the ears are right
DAMAGE = 100           # damage done by the tiger
PRICE = 1.0            # price of listening once
STEPS_AHEAD = 40       # plan this many steps ahead
PLAYER = "plan"        # plan, qmdp, memoryless
SEED = 4
GAMMA, GOLD, EPISODE = 0.95, 10, 60

LISTEN, LEFT, RIGHT = 0, 1, 2
NAMES, COLORS = ["listen", "open left", "open right"], ["C0", "C1", "C2"]
grid = np.linspace(0, 1, 1001)          # belief that the tiger is on the left
ends = np.column_stack([grid, 1 - grid])


def prune(lines, actions):
    """Keep the lines that are on top for more than two beliefs of the grid (0.2%)."""
    on_top, beliefs = np.unique((lines @ ends.T).argmax(0), return_counts=True)
    keep = on_top[beliefs > 2]
    return lines[keep], actions[keep]


def make_plan(ears, damage, price, steps):
    """Value iteration on lines. A line = value if the tiger is (left, right)."""
    lines, actions = np.zeros((1, 2)), np.array([LISTEN])
    hear_left = np.array([ears, 1 - ears])              # P(growl left | tiger left, right)
    for _ in range(steps):
        fresh = GAMMA * (lines @ [0.5, 0.5]).max()      # after a door: tiger placed at random
        doors = fresh + np.array([[-damage, GOLD], [GOLD, -damage]])
        after_left, _ = prune(lines * hear_left, actions)
        after_right, _ = prune(lines * (1 - hear_left), actions)
        # listening: choose one follow-up plan for each growl
        listen = -price + GAMMA * (after_left[:, None] + after_right[None]).reshape(-1, 2)
        lines = np.vstack([listen, doors])
        lines, actions = prune(lines, np.r_[np.zeros(len(listen), int), LEFT, RIGHT])
    return lines, actions


def belief(ahead, ears):
    """Belief when the left is this many growls ahead (Bayes' rule)."""
    return ears**ahead / (ears**ahead + (1 - ears)**ahead) if ahead >= 0 else 1 - belief(-ahead, ears)


def growls_needed(opens, ears):
    """How many growls one side must be ahead before a door is opened."""
    return next((n for n in range(61) if opens(belief(n, ears))), np.inf)


def qmdp_opens(p):
    """QMDP expects to know everything after this step, so only the reward now counts."""
    return GOLD * max(p, 1 - p) - DAMAGE * min(p, 1 - p) > -PRICE


def reward_per_step(n, ears):
    """Long-run average of 'open when n growls ahead': a random walk between two walls."""
    if n == np.inf:
        return -PRICE
    wrong = 1 - belief(n, ears)
    listens = n * n if ears == 0.5 else n * (1 - 2 * wrong) / (2 * ears - 1)
    return (GOLD * (1 - wrong) - DAMAGE * wrong - PRICE * listens) / (listens + 1)


def play(needed, rng):
    """One episode: rows of (belief, action, met the tiger)."""
    ahead, tiger_left, rows = 0, rng.random() < 0.5, []
    for _ in range(EPISODE):
        p = belief(ahead, EARS_RIGHT)
        if abs(ahead) < needed:
            rows.append((p, LISTEN, False))
            ahead += 1 if (rng.random() < EARS_RIGHT) == tiger_left else -1
        else:
            action = RIGHT if ahead > 0 or (ahead == 0 and rng.random() < 0.5) else LEFT
            rows.append((p, action, (action == LEFT) == tiger_left))
            ahead, tiger_left = 0, rng.random() < 0.5
    return rows


# --- compute ------------------------------------------------------------
lines, actions = make_plan(EARS_RIGHT, DAMAGE, PRICE, STEPS_AHEAD)


def plan_opens(p):
    return actions[(lines @ [p, 1 - p]).argmax()] != LISTEN


needed = {"plan": growls_needed(plan_opens, EARS_RIGHT), "qmdp": growls_needed(qmdp_opens, EARS_RIGHT), "memoryless": 1}
rows = play(needed[PLAYER], np.random.default_rng(SEED))
total = sum(-PRICE if a == LISTEN else -DAMAGE if eaten else GOLD for _, a, eaten in rows)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["value", "ears"], ["episode", "episode"]], figsize=(10.5, 6.6), layout="constrained")
values = lines @ ends.T
edge, best = values.max(0), actions[values.argmax(0)]
low, high = edge.min() - 0.35 * np.ptp(edge) - 0.5, edge.max() + 0.1 * np.ptp(edge)
for line, a in zip(values, actions):
    ax["value"].plot(grid, line, color=COLORS[a], lw=0.8, alpha=0.5)
for a in range(3):
    ax["value"].plot(grid, np.where(best == a, edge, np.nan), color=COLORS[a], lw=3.5, label=NAMES[a])
    ax["value"].fill_between(grid, low, low + 0.06 * (high - low), where=best == a, color=COLORS[a])
ax["value"].set(ylim=(low, high), xlabel="belief that the tiger is on the left", ylabel="value",
                title=f"{len(lines)} plans on the upper edge")
ax["value"].legend(loc="upper center")

accuracies = np.linspace(0.5, 1, 101)
rules = {"best listening rule": [max([reward_per_step(n, e) for n in range(12)] + [-PRICE]) for e in accuracies],
         "QMDP": [reward_per_step(growls_needed(qmdp_opens, e), e) for e in accuracies],
         "no memory": [reward_per_step(1, e) for e in accuracies]}
for (name, curve), style in zip(rules.items(), [dict(color="C0", lw=3), dict(color="C6", ls="--"), dict(color="C3")]):
    ax["ears"].plot(accuracies, curve, label=name, **style)
ax["ears"].plot(EARS_RIGHT, reward_per_step(needed["plan"], EARS_RIGHT), "o", mfc="none", mec="k", ms=12, label="the plan")
ax["ears"].set(ylim=(min(-4, min(rules["best listening rule"]) - 2), 10.5), xlabel="how often the ears are right",
               ylabel="reward per step", title="what each way of playing earns")
ax["ears"].legend()

p, a, eaten = [np.array(v) for v in zip(*rows)]
start = 0
for end in np.r_[np.flatnonzero(a != LISTEN), EPISODE - 1]:
    ax["episode"].plot(np.arange(start, end + 1), p[start:end + 1], ".-", color="C0", lw=1.4)
    start = end + 1
for action in (LEFT, RIGHT):
    won = (a == action) & ~eaten
    ax["episode"].plot(np.flatnonzero(won), p[won], "o", color=COLORS[action], ms=10, label=f"{NAMES[action]}: gold")
ax["episode"].plot(np.flatnonzero(eaten), p[eaten], "X", color="C7", ms=12, label="meets the tiger")
ax["episode"].axhline(0.5, color="0.6", ls=":")
ax["episode"].set(xlabel="step", ylabel="belief: tiger left", ylim=(-0.06, 1.06),
                  title=f"one episode played by: {PLAYER} (total reward {total:.0f})")
ax["episode"].legend(loc="upper left", bbox_to_anchor=(1, 1))

print(f"lines on the upper edge    {len(lines)}")
print(f"value of not knowing       {edge[500]:.2f}")
for name, n in needed.items():
    print(f"{name:<12}opens when {n} ahead, reward per step {reward_per_step(n, EARS_RIGHT):.2f}")
print(f"episode: {np.sum(a != LISTEN)} doors, {eaten.sum()} tigers, total reward {total:.0f}")
plt.show()
