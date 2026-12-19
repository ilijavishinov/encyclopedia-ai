"""Gridworld: value iteration and Q-learning.

Value iteration computes the best policy from the known rules of the world. Q-learning finds
nearly the same policy by trial and error, without knowing the rules.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRID = ["......G",      # S start, # wall, G goal (+1), P pit (-1)
        ".##...P",
        ".#..#..",
        ".#.....",
        "S......"]
DISCOUNT = 0.9
SLIP = 0.1             # probability of sliding sideways instead of going where you want
STEP_REWARD = -0.04    # reward of every step, -0.5 to 0
ALPHA = 0.3            # Q-learning step size
EPSILON = 0.2          # share of random actions in Q-learning
EPISODES = 500
SWEEPS_SHOWN = 3       # first picture: value iteration stopped after this many sweeps
SEED = 1

cells = np.array([list(row) for row in GRID])
ROWS, COLS = cells.shape
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # up, right, down, left
kind = cells.ravel()                                # states are numbered row by row
start = int(np.flatnonzero(kind == "S")[0])
terminal = np.isin(kind, ["G", "P"])
free = ~terminal & (kind != "#")
end_reward = np.select([kind == "G", kind == "P"], [1.0, -1.0], 0.0)


def transition_table():
    """P[s, a, s2] = probability of landing in s2 after action a in state s."""
    P = np.zeros((kind.size, 4, kind.size))
    for s in np.flatnonzero(free):
        r, c = divmod(s, COLS)
        for a in range(4):
            for move, prob in [(a, 1 - SLIP), ((a + 1) % 4, SLIP / 2), ((a + 3) % 4, SLIP / 2)]:
                r2, c2 = r + MOVES[move][0], c + MOVES[move][1]
                blocked = not (0 <= r2 < ROWS and 0 <= c2 < COLS) or cells[r2, c2] == "#"
                P[s, a, s if blocked else r2 * COLS + c2] += prob
    return P


def value_iteration(P, max_sweeps=10_000, tolerance=1e-4):
    """Apply the Bellman equation to all states at once until nothing changes any more."""
    V = end_reward.copy()
    for sweep in range(1, max_sweeps + 1):
        Q = STEP_REWARD + DISCOUNT * P @ V
        new = np.where(free, Q.max(axis=1), V)      # goal and pit keep their reward
        change, V = abs(new - V).max(), new
        if change < tolerance:
            break
    return V, STEP_REWARD + DISCOUNT * P @ V, sweep


def q_learning(P, rng):
    """Learn from single experienced steps. P only plays the world here: the agent never reads it."""
    Q, returns = np.zeros((kind.size, 4)), []
    for _ in range(EPISODES):
        s, total, steps = start, 0.0, 0
        while not terminal[s] and steps <= 200:
            if rng.random() < EPSILON:
                a = rng.integers(4)                                     # explore
            else:
                a = rng.choice(np.flatnonzero(Q[s] == Q[s].max()))      # best known action, random ties
            s2 = rng.choice(kind.size, p=P[s, a])
            reward = STEP_REWARD + DISCOUNT * end_reward[s2]
            target = reward + (0 if terminal[s2] else DISCOUNT * Q[s2].max())
            Q[s, a] += ALPHA * (target - Q[s, a])
            total += DISCOUNT**steps * reward
            s, steps = s2, steps + 1
        returns.append(total)
    return Q, np.array(returns)


# --- compute ------------------------------------------------------------
P = transition_table()
V_early, Q_early, _ = value_iteration(P, max_sweeps=SWEEPS_SHOWN)
V_best, Q_best, sweeps = value_iteration(P)
Q_learned, returns = q_learning(P, np.random.default_rng(SEED))
V_learned = np.where(free, Q_learned.max(axis=1), end_reward)
average = [returns[max(0, i - 49):i + 1].mean() for i in range(EPISODES)]


# --- draw ---------------------------------------------------------------
def draw_world(ax, V, Q, title):
    ax.imshow(np.where(kind == "#", np.nan, V).reshape(ROWS, COLS), cmap="RdBu", vmin=-1, vmax=1)
    for s in range(kind.size):
        r, c = divmod(s, COLS)
        if terminal[s]:
            ax.text(c, r, f"{end_reward[s]:+.0f}", ha="center", va="center", color="w", weight="bold")
        elif free[s]:
            ink = "w" if abs(V[s]) > 0.65 else "k"
            ax.text(c, r + 0.36, f"{V[s]:.2f}", ha="center", va="center", fontsize=7.5, color=ink)
            if np.any(Q[s] != 0):
                dr, dc = MOVES[Q[s].argmax()]
                ax.annotate("", (c + 0.25 * dc, r - 0.12 + 0.25 * dr), (c - 0.2 * dc, r - 0.12 - 0.2 * dr),
                            arrowprops={"arrowstyle": "-|>", "color": ink})
    ax.set(title=title, xticks=[], yticks=[], facecolor="0.35")
    ax.grid(False)


fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
draw_world(axes[0, 0], V_early, Q_early, f"value iteration after {SWEEPS_SHOWN} sweeps")
draw_world(axes[0, 1], V_best, Q_best, f"value iteration, converged ({sweeps} sweeps)")
draw_world(axes[1, 0], V_learned, Q_learned, f"Q-learning after {EPISODES} episodes")
axes[1, 1].plot(average, label="Q-learning, mean of the last 50 episodes")
axes[1, 1].axhline(V_best[start], color="k", ls="--", label="best possible: V*(start)")
axes[1, 1].set(title="return per episode", xlabel="episode", ylabel="discounted return",
               ylim=(min(-1.2, 1.1 * min(average)), 1))
axes[1, 1].legend(loc="upper right")

agree = (Q_learned.argmax(axis=1) == Q_best.argmax(axis=1))[free].mean()
print(f"value iteration   {sweeps} sweeps, V*(start) = {V_best[start]:.3f}")
print(f"Q-learning        {EPISODES} episodes, V(start) = {V_learned[start]:.3f}")
print(f"average return of the last 50 episodes (with exploration): {average[-1]:.3f}")
print(f"same best action as value iteration in {agree:.0%} of the cells")
plt.show()
