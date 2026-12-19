"""Multi-agent RL & self-play.

Two learners play a small game against each other, round after round. Shows how
their current policies circle while the averages approach the equilibrium.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GAME = "rps"           # rps, pennies, prisoner, stag
METHOD = "gradient"    # gradient, latest, fictitious, regret, optimistic
LEARNING_RATE = 0.1    # for gradient and optimistic
ROCK_PAYOFF = 1.0      # what rock earns against scissors
START = None           # None = default start, or two lists of probabilities
ROUNDS = 600

k = ROCK_PAYOFF
GAMES = {              # name: (actions, pay-off of player 1, zero-sum?, default start, an equilibrium)
    "rps": (["rock", "paper", "scissors"], [[0, -1, k], [1, 0, -1], [-k, 1, 0]], True,
            [[0.6, 0.25, 0.15], [0.25, 0.5, 0.25]], [1 / (k + 2), k / (k + 2), 1 / (k + 2)]),
    "pennies": (["heads", "tails"], [[1, -1], [-1, 1]], True, [[0.7, 0.3], [0.6, 0.4]], [0.5, 0.5]),
    "prisoner": (["cooperate", "defect"], [[3, 0], [5, 1]], False, [[0.9, 0.1], [0.8, 0.2]], [0, 1]),
    "stag": (["stag", "hare"], [[4, 0], [3, 3]], False, [[0.8, 0.2], [0.6, 0.4]], [1, 0]),
}
actions, table, zero_sum, default_start, equilibrium = GAMES[GAME]
table = np.array(table, float)
PAYOFF = [table, -table.T if zero_sum else table]     # PAYOFF[player][own action, other's action]


def action_values(policies):
    """Expected reward of every action of both players against the other's policy."""
    return np.array([PAYOFF[i] @ policies[1 - i] for i in (0, 1)])


def exploitability(policies):
    """How much a perfect opponent could gain, averaged over the two players."""
    values = action_values(policies)
    return np.mean([values[i].max() - values[i] @ policies[i] for i in (0, 1)])


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# --- learn --------------------------------------------------------------
policy = np.array(START or default_start, float)
n = len(actions)
logits, regret, total, previous = np.log(np.maximum(policy, 1e-6)), np.zeros((2, n)), np.zeros((2, n)), None
current, average = [], []
for t in range(1, ROUNDS + 1):
    total += policy
    current.append(policy)
    average.append(total / t)
    values = action_values(policy)
    if METHOD in ("gradient", "optimistic"):           # natural policy gradient of a softmax policy
        ahead = 0 if previous is None or METHOD == "gradient" else values - previous
        logits = logits + LEARNING_RATE * (values + ahead)
        policy, previous = softmax(logits), values
    elif METHOD == "regret":                           # play in proportion to positive regret
        regret += values - (policy * values).sum(1, keepdims=True)
        positive = np.maximum(regret, 0)
        sums = positive.sum(1, keepdims=True)
        policy = np.where(sums > 1e-12, positive / np.maximum(sums, 1e-12), policy)
    else:                                              # best answer to the latest or to the average opponent
        opponent = policy if METHOD == "latest" else average[-1]
        policy = np.eye(n)[action_values(opponent).argmax(1)]
current, average = np.array(current), np.array(average)
gap_now = np.array([exploitability(p) for p in current])
gap_average = np.array([exploitability(p) for p in average])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.25], layout="constrained")
if n == 3:                                             # the policies of one player are points in a triangle
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    left.plot(*np.r_[corners, corners[:1]].T, color="0.6")
    for name, (x, y), where in zip(actions, corners, ["top", "top", "bottom"]):
        left.text(x, y + (0.03 if where == "bottom" else -0.03), name, ha="center", va=where, weight="bold")
    for i in (0, 1):
        left.plot(*(current[-150:, i] @ corners).T, color=f"C{i}", lw=1, alpha=0.7, label=f"player {i + 1}, last 150 rounds")
    left.plot(*(average[:, 0] @ corners).T, color="C2", lw=3, label="player 1, average so far")
    left.plot(*(np.array(equilibrium) @ corners), "kx", ms=10, mew=2.5, label="equilibrium")
    left.set(aspect="equal", xticks=[], yticks=[], ylim=(-0.12, 1.25))
    left.grid(False)
    left.spines[:].set_visible(False)
else:                                                  # one number per player: a point in the unit square
    g = np.linspace(0.05, 0.95, 11)
    x, y = np.meshgrid(g, g)
    push = np.array([[action_values(np.array([[a, 1 - a], [b, 1 - b]])) for a in g] for b in g])
    push = push[..., 0] - push[..., 1]
    left.quiver(x, y, x * (1 - x) * push[..., 0], y * (1 - y) * push[..., 1], color="0.6")
    left.plot(current[:, 0, 0], current[:, 1, 0], color="C0", lw=1.3, label="both players now")
    left.plot(average[:, 0, 0], average[:, 1, 0], color="C2", lw=3, label="average so far")
    points = [equilibrium[0]] + ([0, 0.75] if GAME == "stag" else [])
    left.plot(points, points, "kx", ms=10, mew=2.5, label="equilibrium")
    left.set(xlabel=f'player 1: probability of "{actions[0]}"', ylabel=f'player 2: probability of "{actions[0]}"')
left.set_title(f"{GAME}, method: {METHOD}")
left.legend(loc="upper left", fontsize=7.5)
right.semilogy(np.arange(1, ROUNDS + 1), np.maximum(gap_now, 1e-4), lw=1.3, label="current policies")
right.semilogy(np.arange(1, ROUNDS + 1), np.maximum(gap_average, 1e-4), color="C2", lw=2.8, label="average policies")
right.set(title="exploitability (0 = equilibrium)", xlabel="round")
right.legend()


def text(p):
    return " / ".join(f"{v:.2f}" for v in p)


rewards = [np.mean([p[i] @ PAYOFF[i] @ p[1 - i] for p in current]) for i in (0, 1)]
print(f"actions                    {' / '.join(actions)}")
print(f"player 1 now               {text(current[-1, 0])}")
print(f"player 1 average           {text(average[-1, 0])}")
print(f"an equilibrium             {text(equilibrium)}")
print(f"exploitability now         {gap_now[-1]:.3f}")
print(f"exploitability of averages {gap_average[-1]:.3f}")
print(f"mean reward of the players {round(rewards[0], 2) + 0:.2f}, {round(rewards[1], 2) + 0:.2f}")
plt.show()
