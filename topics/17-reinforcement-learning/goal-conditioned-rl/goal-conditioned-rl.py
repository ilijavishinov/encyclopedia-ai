"""Goal-conditioned Q-learning with hindsight experience replay on a 9 x 9 grid.

The table Q(s, a, g) takes the goal as an input. The reward is 1 only on reaching the goal. Three agents
with the same settings differ only in how replayed transitions are relabelled: not at all, with the
episode's final state, or with states reached later in the episode ("future").
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
D = 8            # goal distance in moves (1..14)
RATIO = 4        # replayed updates per move taken (1..8)
K = 4            # relabelled goals per original goal: a replayed transition is relabelled with prob K/(K+1)
SHOW = "future"  # agent whose policy is drawn: "none", "final" or "future"
SEED = 11
N, T, GAMMA, LR, EPS, EPISODES, EVAL, BUF, NTEST = 9, 25, 0.95, 0.5, 0.2, 2000, 50, 500, 100
S = N * N

MOVES = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])
xy = np.array([divmod(s, N) for s in range(S)])
NXT = np.array([[np.clip(xy[s] + m, 0, N - 1) @ [N, 1] for m in MOVES] for s in range(S)])
DIST = np.abs(xy[:, None, :] - xy[None, :, :]).sum(-1)       # Manhattan distance between cells


def pair(rng, d):
    while True:
        s = rng.integers(S)
        goals = np.flatnonzero(DIST[s] == d)
        if len(goals):
            return s, rng.choice(goals)


def greedy(Q, s, g, rng):                      # best move, ties broken at random
    q = Q[s, g]
    return rng.choice(np.flatnonzero(q == q.max()))


def rollout(Q, s, g, rng, eps):
    traj = []
    for _ in range(T):
        a = rng.integers(4) if rng.random() < eps else greedy(Q, s, g, rng)
        traj.append((s, a, NXT[s, a]))
        s = NXT[s, a]
        if s == g:
            break
    return traj


rng_t = np.random.default_rng(99)
test = [pair(rng_t, D) for _ in range(NTEST)]


def success(Q):
    rng = np.random.default_rng(7)
    return np.mean([rollout(Q, s, g, rng, 0)[-1][2] == g for s, g in test])


def train(strategy):
    rng, Q, buf = np.random.default_rng(SEED), np.zeros((S, S, 4)), []
    p = {"none": 0.0, "final": 0.5, "future": K / (K + 1)}[strategy]
    curve = [success(Q)]
    for ep in range(1, EPISODES + 1):
        s0, g = pair(rng, D)
        traj = rollout(Q, s0, g, rng, EPS)
        buf = (buf + [(traj, g)])[-BUF:]
        for _ in range(RATIO * len(traj)):
            tr, goal = buf[rng.integers(len(buf))]
            t = rng.integers(len(tr))
            s, a, s2 = tr[t]
            if rng.random() < p:                # hindsight: a state actually reached later in this episode
                goal = tr[-1][2] if strategy == "final" else tr[rng.integers(t, len(tr))][2]
            target = 1.0 if s2 == goal else GAMMA * Q[s2, goal].max()
            Q[s, goal, a] += LR * (target - Q[s, goal, a])
        if ep % EVAL == 0:
            curve.append(success(Q))
    return Q, np.array(curve)


runs = {st: train(st) for st in ["none", "final", "future"]}
eps_axis = np.arange(0, EPISODES + 1, EVAL)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for i, (st, (Q, c)) in enumerate(runs.items()):
    a1.plot(eps_axis, c, f"C{[1, 2, 0][i]}", lw=2, label={"none": "no relabelling", "final": "HER · final",
                                                          "future": "HER · future"}[st])
a1.set(xlabel="training episodes", ylabel="test success", ylim=(0, 1.02), title=f"goal distance {D}, replay ratio {RATIO}")
a1.legend()

Q, g = runs[SHOW][0], test[0][1]
V = Q[:, g].max(1).reshape(N, N)                 # value of each cell for this goal
a2.imshow(V.T, origin="lower", cmap="Blues", vmin=0, vmax=1)
a2.grid(False)
best = Q[:, g].argmax(1)
for s in range(S):
    if s != g and V.flat[s] > 0:
        (x, y), (dx, dy) = xy[s], MOVES[best[s]]
        a2.arrow(x - 0.25 * dx, y - 0.25 * dy, 0.5 * dx, 0.5 * dy, head_width=0.15, color="k", length_includes_head=True)
a2.plot(*xy[g], "*", color="C3", ms=16)
a2.set(title=f"{SHOW}: value and greedy moves toward ★", xticks=[], yticks=[])

print("success after", EPISODES, "episodes:", {st: round(float(c[-1]), 2) for st, (_, c) in runs.items()})
print("chance before training:", runs["none"][1][0])
plt.show()
