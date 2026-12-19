"""Eligibility traces & TD(λ).

Shows how one reward at the end of a walk teaches the whole path when states
keep a fading trace, and how the best λ depends on the learning rate.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LAMBDA = 0.8             # trace decay
ALPHA = 0.5              # learning rate in the room
GAMMA = 0.95             # discount in the room
TRACE = "accumulating"   # accumulating, replacing, dutch
EPISODES = 1             # walks through the room before the maps are drawn
RUNS = 100               # repetitions of the 19-state walk (the page uses 30)
SEED = 2

ROWS, COLS = 5, 8
START, GOAL = (4, 0), (0, 7)
MOVES, CHANCE = [(-1, 0), (0, 1), (1, 0), (0, -1)], [0.3, 0.4, 0.15, 0.15]    # up, right, down, left


def td_lambda(V, states, rewards, alpha, lam, gamma, trace):
    """Online TD(λ) on one finished episode. Changes V in place, returns the final traces."""
    e = np.zeros_like(V)
    v_old = 0.0
    for t, reward in enumerate(rewards):
        s = states[t]
        v = V[s]
        v_next = V[states[t + 1]] if t + 1 < len(rewards) else 0.0      # nothing follows the end
        surprise = reward + gamma * v_next - v
        fade = gamma * lam
        seen = e[s]
        e *= fade
        if trace == "accumulating":
            e[s] += 1
        elif trace == "replacing":
            e[s] = 1
        else:                                                           # dutch trace = true online TD(λ)
            e[s] = fade * seen * (1 - alpha) + 1
            V += alpha * (v - v_old) * e
            V[s] -= alpha * (v - v_old)
        V += alpha * surprise * e
        v_old = v_next
    return e


def view_difference(V, states, rewards, lam, gamma):
    """Backward view minus forward view for one episode, with V held fixed."""
    T = len(rewards)
    backward, forward, e = np.zeros_like(V), np.zeros_like(V), np.zeros_like(V)
    v = np.array([V[s] for s in states[:T]] + [0.0])
    for t in range(T):
        e *= gamma * lam
        e[states[t]] += 1
        backward += (rewards[t] + gamma * v[t + 1] - v[t]) * e
    G = 0.0
    for t in reversed(range(T)):                                        # λ-return, computed from the end
        G = rewards[t] + gamma * ((1 - lam) * v[t + 1] + lam * G)
        forward[states[t]] += G - v[t]
    return abs(backward - forward).max()


# --- the room -----------------------------------------------------------
rng = np.random.default_rng(SEED)
V = np.zeros((ROWS, COLS))
for _ in range(EPISODES):
    path = [START]
    while path[-1] != GOAL:
        (dr, dc), (r, c) = MOVES[rng.choice(4, p=CHANCE)], path[-1]
        path.append((min(max(r + dr, 0), ROWS - 1), min(max(c + dc, 0), COLS - 1)))
    rewards = [0.0] * (len(path) - 2) + [1.0]
    difference = view_difference(V, path, rewards, LAMBDA, GAMMA)
    traces = td_lambda(V, path, rewards, ALPHA, LAMBDA, GAMMA, TRACE)

# --- the 19-state random walk: reward -1 at the left exit, +1 at the right ---
truth = (np.arange(19) - 9) / 10
walks = []
for _ in range(RUNS * 10):
    states = [9]
    while 0 <= states[-1] < 19:
        states.append(states[-1] + rng.choice([-1, 1]))
    walks.append((states, [0.0] * (len(states) - 2) + [np.sign(states[-1] - 9.0)]))


def pack(walks):
    """All runs side by side, so that one numpy step moves every run (idle runs wait in place)."""
    longest = max(len(r) for _, r in walks)
    S = np.array([s[:-1] + [9] * (longest + 1 - len(r)) for s, r in walks])
    R = np.array([r + [0.0] * (longest - len(r)) for _, r in walks])
    live = np.array([[t < len(r) for t in range(longest + 1)] for _, r in walks])
    return S, R, live


episodes = [pack(walks[k::10]) for k in range(10)]


def error(lam, alphas, trace):
    """Error averaged over states, runs and the first 10 episodes, for every α at once."""
    a = np.array(alphas)[:, None, None]
    V, total = np.zeros((len(alphas), RUNS, 19)), 0
    run = np.arange(RUNS)
    for S, R, live in episodes:
        e, v_old = np.zeros_like(V), np.zeros((len(alphas), RUNS))
        for t in range(R.shape[1]):
            on = live[:, t]
            here = np.eye(19)[S[:, t]]
            v, v_next = V[:, run, S[:, t]], V[:, run, S[:, t + 1]] * live[:, t + 1]
            seen = (e * here).sum(-1, keepdims=True)
            add = {"accumulating": 1, "replacing": 1 - lam * seen, "dutch": 1 - a * lam * seen}[trace]
            e = lam * e + add * here
            step = a * (R[:, t] + v_next - v)[..., None] * e
            if trace == "dutch":
                step += a * (v - v_old)[..., None] * (e - here)
            V = V + on[:, None] * step
            v_old = np.where(on, v_next, v_old)
        total += np.sqrt(((V - truth) ** 2).mean(-1)).mean(-1)
    return np.where(total / 10 < 2, total / 10, np.nan)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["trace", "value"], ["weights", "error"]], figsize=(9.5, 7),
                             height_ratios=[1, 1.2], layout="constrained")
for key, M, title in [("trace", traces, "traces at the end of the walk"), ("value", V, "values learned")]:
    ax[key].imshow(M, vmin=0, vmax=1.5)
    ax[key].plot(*np.array(path).T[::-1], color="0.5", lw=1)
    for (r, c), m in np.ndenumerate(M):
        if m > 0.005:
            ax[key].text(c, r, f"{m:.2f}", ha="center", va="center", fontsize=8)
    ax[key].text(GOAL[1], GOAL[0], "goal", ha="center", va="center")
    ax[key].set(title=title, xticks=[], yticks=[])
    ax[key].grid(False)
n = np.arange(1, 13)
weights = np.where(n < 12, (1 - LAMBDA) * LAMBDA ** (n - 1.0), LAMBDA ** 11)
ax["weights"].bar(n, weights, color=["C0"] * 11 + ["C3"])
ax["weights"].set(title="weight of each n-step target, 12 steps before the end", xlabel="look-ahead n (last: full return)")

alphas = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
print(f"room                 {len(path) - 1} steps in the last walk, {(V > 0.005).sum()} cells have learned something")
print(f"views differ by      {difference:.1e}")
np.seterr(over="ignore", invalid="ignore")                              # large α with large λ explodes
for lam, color in [(0, "C1"), (0.4, "C3"), (0.8, "C2"), (0.95, "C6"), (1, "C7"), (LAMBDA, "k")]:
    y = error(lam, alphas, TRACE)
    mine = color == "k"
    ax["error"].plot(alphas, y, "--" if mine else "-", color=color, label=f"λ = {lam}" + (" (yours)" if mine else ""))
    print(f"λ = {lam:<17}best error {np.nanmin(y):.3f} at α = {alphas[np.nanargmin(y)]}" + (" (yours)" if mine else ""))
ax["error"].set(title=f"19-state walk, {TRACE} traces", xlabel="learning rate α", ylabel="average error", ylim=(0.2, 0.6))
ax["error"].legend(ncols=2)
plt.show()
