"""Deep Q-network (DQN) in a room with a wall.

A point agent learns to reach the goal. A small neural network, trained with hand-written
backpropagation, replaces the Q-table; replay and a target network keep the training stable.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REPLAY = True          # train on random old steps (False: only on the last 32 steps)
TARGET_NETWORK = True  # compute targets with a frozen copy of the network
DOUBLE_DQN = False     # online network chooses the next action, target network rates it
STEPS = 30_000         # environment steps (the page goes up to 120,000)
SEED = 1

GOAL, GOAL_RADIUS = np.array([0.85, 0.85]), 0.08
WALL = (0, 0.65, 0.45, 0.55)                                 # x from, x to, y from, y to
MOVES = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])         # up, right, down, left
STEP_SIZE, GAMMA, LEARNING_RATE = 0.05, 0.97, 2e-3
HIDDEN, BATCH, SYNC_EVERY, MAX_EPISODE = 64, 32, 300, 100
rng = np.random.default_rng(SEED)


def in_wall(p):
    return (WALL[0] <= p[..., 0]) & (p[..., 0] <= WALL[1]) & (WALL[2] <= p[..., 1]) & (p[..., 1] <= WALL[3])


def at_goal(p):
    return np.hypot(*(p - GOAL).T) < GOAL_RADIUS


def random_start():
    while True:
        p = rng.random(2)
        if not in_wall(p) and not at_goal(p):
            return p


def env_step(p, action):
    """Move a little; walls block. Reward +1 at the goal, -0.01 for every other step."""
    new = np.clip(p + STEP_SIZE * MOVES[action] + rng.normal(0, 0.005, 2), 0, 1)
    new = p if in_wall(new) else new
    done = bool(at_goal(new))
    return new, 1.0 if done else -0.01, done


def forward(net, p):
    """Position -> one Q-value per action."""
    W1, b1, W2, b2 = net
    hidden = np.tanh((2 * p - 1) @ W1 + b1)
    return hidden, hidden @ W2 + b2


def train_step(net, frozen, adam, states, actions, rewards, next_states, done):
    """One gradient step on (Q(s, a) - target)^2 / 2. Returns the mean |TD error|."""
    rows = np.arange(len(actions))
    next_q = forward(frozen if TARGET_NETWORK else net, next_states)[1]
    chosen = (forward(net, next_states)[1] if DOUBLE_DQN else next_q).argmax(axis=1)
    target = rewards + GAMMA * ~done * next_q[rows, chosen]          # at the goal there is no future

    hidden, q = forward(net, states)
    td_error = q[rows, actions] - target
    d_q = np.zeros_like(q)
    d_q[rows, actions] = td_error / len(actions)                     # only the action taken is corrected
    d_hidden = (d_q @ net[2].T) * (1 - hidden**2)
    grads = [(2 * states - 1).T @ d_hidden, d_hidden.sum(0), hidden.T @ d_q, d_q.sum(0)]

    adam["t"] += 1
    for w, g, m, v in zip(net, grads, adam["m"], adam["v"]):
        m += 0.1 * (g - m)
        v += 0.001 * (g**2 - v)
        w -= LEARNING_RATE * (m / (1 - 0.9 ** adam["t"])) / (np.sqrt(v / (1 - 0.999 ** adam["t"])) + 1e-8)
    return abs(td_error).mean()


# --- train --------------------------------------------------------------
net = [rng.normal(0, 1, (2, HIDDEN)), rng.normal(0, 0.5, HIDDEN),
       rng.normal(0, 0.1, (HIDDEN, 4)), np.zeros(4)]
frozen = [w.copy() for w in net]
adam = {"t": 0, "m": [np.zeros_like(w) for w in net], "v": [np.zeros_like(w) for w in net]}
S, A, R = np.zeros((STEPS, 2)), np.zeros(STEPS, int), np.zeros(STEPS)     # the replay memory
S2, DONE = np.zeros((STEPS, 2)), np.zeros(STEPS, bool)
td, success_at, successes, episode, last_path = [], [], [], [random_start()], []
for t in range(STEPS):
    epsilon = max(0.05, 1 - t / 15_000)                                  # explore less and less
    s = episode[-1]
    a = rng.integers(4) if rng.random() < epsilon else forward(net, s)[1].argmax()
    s2, r, done = env_step(s, a)
    S[t], A[t], R[t], S2[t], DONE[t] = s, a, r, s2, done
    if t >= 63:
        first = max(0, t - 19_999)                                       # the memory keeps 20,000 steps
        pick = rng.integers(first, t + 1, BATCH) if REPLAY else np.arange(t + 1 - BATCH, t + 1)
        td.append(train_step(net, frozen, adam, S[pick], A[pick], R[pick], S2[pick], DONE[pick]))
        if adam["t"] % SYNC_EVERY == 0:
            frozen = [w.copy() for w in net]
    episode.append(s2)
    if done or len(episode) > MAX_EPISODE:
        successes.append(done)
        success_at.append(t)
        last_path, episode = np.array(episode), [random_start()]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["room", "success"], ["room", "td"]], figsize=(11, 5.5), width_ratios=[1.15, 1],
                             layout="constrained")
g = (np.arange(100) + 0.5) / 100
points = np.stack(np.meshgrid(g, g), -1)
value = np.where(in_wall(points), np.nan, forward(net, points)[1].max(axis=-1))
image = ax["room"].imshow(value, origin="lower", extent=(0, 1, 0, 1))
fig.colorbar(image, ax=ax["room"], label="max Q(s, a)", shrink=0.8)
coarse = points[5::10, 5::10].reshape(-1, 2)
coarse = coarse[~in_wall(coarse)]
arrows = MOVES[forward(net, coarse)[1].argmax(axis=1)]
ax["room"].quiver(*coarse.T, *arrows.T, pivot="mid", scale=22, width=0.004, color="0.15",
                  label="greedy action")
ax["room"].plot(*last_path.T, color="C1", lw=2.5, label="last episode")
ax["room"].add_patch(plt.Circle(GOAL, GOAL_RADIUS, fill=False, color="C2", lw=3, label="goal"))
ax["room"].set(title=f"learned values after {STEPS:,} steps (grey: wall)", facecolor="0.4")
ax["room"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=3)
ax["room"].grid(False)

rate = [np.mean(successes[max(0, i - 49):i + 1]) for i in range(len(successes))]
ax["success"].plot(success_at, rate)
ax["success"].set(title="success rate, last 50 episodes", ylim=(0, 1.05))
blocks = np.reshape(td[:len(td) // 150 * 150], (-1, 150)).mean(axis=1)
ax["td"].plot(64 + 150 * np.arange(len(blocks)), blocks, color="C1")
ax["td"].set(title="mean |TD error| (average of 150 updates)", xlabel="environment steps", ylim=(0, None))
ax["td"].sharex(ax["success"])

print(f"replay {REPLAY}, target network {TARGET_NETWORK}, double DQN {DOUBLE_DQN}")
print(f"{STEPS:,} steps, {len(successes)} episodes, exploration now {epsilon:.2f}")
print(f"success in the last 50 episodes: {rate[-1]:.0%}")
print(f"mean |TD error|, last 3,000 updates: {np.mean(td[-3000:]):.4f}")
plt.show()
