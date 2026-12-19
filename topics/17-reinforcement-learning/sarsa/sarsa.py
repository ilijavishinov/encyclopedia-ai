"""SARSA, expected SARSA & Q-learning on the cliff walk.

Trains many independent learners at once on the cliff grid and compares the
route each method prefers with the reward it earns while still exploring.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPSILON = 0.1      # exploration rate
ALPHA = 0.5        # learning rate
WIND = 0.0         # chance of a push toward the cliff after each step
EPISODES = 500
EPSILON_DECAYS = False
RUNS = 30          # independent learners per method
SEED = 0

ROWS, COLS, MAX_STEPS = 4, 12, 300
START, GOAL = 36, 47                          # cells are numbered row by row
CLIFF = np.zeros(48, bool)
CLIFF[37:47] = True
METHODS = {"SARSA": "C0", "expected SARSA": "C2", "Q-learning": "C1"}

row, col = np.divmod(np.arange(48), COLS)
NEXT = np.c_[np.maximum(row - 1, 0) * COLS + col, row * COLS + np.minimum(col + 1, COLS - 1),      # up, right
             np.minimum(row + 1, ROWS - 1) * COLS + col, row * COLS + np.maximum(col - 1, 0)]      # down, left


def learn(alpha, episodes, runs, rng):
    """Every combination of method, learning rate and run is one learner; all walk side by side."""
    alpha = np.atleast_1d(alpha)
    shape = (len(METHODS), len(alpha), runs)
    method, rate, _ = (i.ravel() for i in np.indices(shape))
    rate, n = alpha[rate], method.size
    Q, who = np.zeros((n, 48, 4)), np.arange(n)
    rewards, visits, falls = np.zeros((episodes, n)), np.zeros((n, 48)), np.zeros(n)

    def choose(q, eps):
        """ε-greedy action for every learner; tiny noise breaks ties at random."""
        greedy = (q + 1e-9 * rng.random(q.shape)).argmax(1)
        return np.where(rng.random(n) < eps, rng.integers(0, 4, n), greedy)

    for ep in range(episodes):
        eps = EPSILON * max(0, 1 - ep / (0.8 * episodes)) if EPSILON_DECAYS else EPSILON
        s, walking = np.full(n, START), np.ones(n, bool)
        a = choose(Q[who, s], eps)
        for _ in range(MAX_STEPS):
            s2 = NEXT[s, a]
            s2 = np.where(rng.random(n) < WIND, NEXT[s2, 2], s2)
            fell = CLIFF[s2]
            reward = np.where(fell, -100.0, -1.0)
            s2 = np.where(fell, START, s2)
            q2 = Q[who, s2]
            a2 = choose(q2, eps)
            future = np.choose(method, [
                q2[who, a2],                                    # SARSA: the action really taken next
                (1 - eps) * q2.max(1) + eps * q2.mean(1),       # expected SARSA: average over the policy
                q2.max(1)])                                     # Q-learning: pretend to be perfect
            Q[who, s, a] += walking * rate * (reward + future - Q[who, s, a])    # Q(goal) stays 0, no discount
            rewards[ep] += walking * reward
            if ep >= episodes - 100:
                visits[who, s] += walking
                falls += fell & walking
            s, a = s2, a2
            walking &= s != GOAL
            if not walking.any():
                break
    average = [x.reshape(shape + x.shape[1:]).mean(2) for x in (rewards.T, Q, visits, falls[:, None])]
    return average                                              # each indexed by [method, learning rate]


def greedy_path(Q):
    path = [START]
    while path[-1] != GOAL and len(path) < 40 and not CLIFF[path[-1]]:
        path.append(NEXT[path[-1], Q[path[-1]].argmax()])
    return np.array(path)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
all_rewards, all_Q, all_visits, all_falls = learn(ALPHA, EPISODES, RUNS, rng)
alphas = np.arange(1, 11) / 10
sweep = learn(alphas, 100, RUNS, rng)[0].mean(-1)              # mean reward over the first 100 episodes

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["SARSA"] * 2, ["expected SARSA"] * 2, ["Q-learning"] * 2, ["reward", "sweep"]],
                             figsize=(8.5, 10), height_ratios=[1, 1, 1, 1.2], layout="constrained")
print(f"{'method':<16}{'greedy path':>12}{'reward':>9}{'falls per 100 episodes':>25}")
for m, (method, color) in enumerate(METHODS.items()):
    rewards, Q, visits = all_rewards[m, 0], all_Q[m, 0], all_visits[m, 0]
    path = greedy_path(Q)
    a = ax[method]
    share = np.where(np.arange(48) == START, np.nan, visits)
    a.imshow(share.reshape(ROWS, COLS), vmin=0, vmax=1.6 * np.nanmax(share))
    a.imshow(np.where(CLIFF, 1.0, np.nan).reshape(ROWS, COLS), cmap="Reds", vmin=0, vmax=3)
    a.plot(path % COLS, path // COLS, color=color, lw=3)
    a.plot(*divmod(GOAL, COLS)[::-1], "*", color=color, ms=14)
    a.text(5.5, 3, "the cliff", ha="center", va="center")
    a.set(title=f"{method}: greedy path of {len(path) - 1} steps (shading: visits)", xticks=[], yticks=[])
    a.grid(False)
    smooth = np.convolve(rewards, np.ones(20) / 20, "valid")
    ax["reward"].plot(np.arange(len(smooth)) + 10, smooth, color=color, label=method)
    ax["sweep"].plot(alphas, sweep[m], "o-", ms=4, color=color)
    print(f"{method:<16}{len(path) - 1:>12}{rewards[-100:].mean():>9.1f}{all_falls[m, 0, 0]:>25.0f}")
ax["reward"].axhline(-13, color="0.5", ls="--", lw=1)
ax["reward"].set(title="reward per episode while learning", xlabel="episode", ylim=(-100, 0))
ax["reward"].legend(loc="lower right")
ax["sweep"].set(title="first 100 episodes", xlabel="learning rate α", ylabel="mean reward", ylim=(-200, -30))
plt.show()
