"""Actor–critic: A2C, A3C & REINFORCE in a corridor.

An actor (table of action preferences) and a critic (table of values) learn
together; REINFORCE learns the same task without a critic. The floor is
slippery and every step pays a random amount, so full returns are noisy.
"""
import math

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORKERS = 8          # N, parallel workers
N_STEPS = 8          # n, real steps before asking the critic
ACTOR_RATE = 0.4
CRITIC_RATE = 0.1
ENTROPY = 0.01       # β
LUCK = 0.2           # standard deviation of the random reward on every step
TOTAL = 16_000       # steps of all workers together
RUNS = 40            # independent runs per method
SEED = 0

CELLS, START, GAMMA, SLIP = 15, 4, 0.97, 0.15
SNACK, FEAST = 0.3, 1.0                       # rewards at the left and right end


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def true_value(p_right):
    """Exact value of a policy: solve V = reward + γ P V. Works for a stack of policies."""
    right = p_right * (1 - SLIP) + (1 - p_right) * SLIP
    inner = np.arange(1, CELLS - 1)
    A = np.zeros(p_right.shape + (CELLS,)) + np.eye(CELLS)
    A[..., inner, inner - 1] -= GAMMA * (1 - right[..., inner])
    A[..., inner, inner + 1] -= GAMMA * right[..., inner]
    A[..., 1, 0] = A[..., -2, -1] = 0         # the ends have no future
    b = np.zeros(p_right.shape)
    b[..., 1] = (1 - right[..., 1]) * SNACK
    b[..., -2] += right[..., -2] * FEAST
    return np.linalg.solve(A, b[..., None])[..., 0]


class Worker:
    def __init__(self, wait, copy):
        self.cell, self.segment, self.wait, self.copy = START, [], wait, copy


def train(method, rng):
    """One run. Plain Python lists: with only 15 cells they are faster than numpy arrays."""
    theta, V = [0.0] * CELLS, [0.0] * CELLS                            # the shared actor and critic
    workers = [Worker(i * N_STEPS // WORKERS if method == "A3C" else 0, (theta[:], V[:])) for i in range(WORKERS)]
    ticks = TOTAL // WORKERS
    u = rng.random((ticks, WORKERS, 2)).tolist()                       # draw all random numbers in advance
    luck = (LUCK * rng.normal(size=(ticks, WORKERS))).tolist()
    snapshots = [theta[:]]

    def learn(team, old_theta, old_V):
        """Gradients come from the (possibly outdated) copies and change the shared tables."""
        d_theta, d_V, count = [0.0] * CELLS, [0.0] * CELLS, [0] * CELLS
        critic = method != "REINFORCE"
        for w in team:
            G = old_V[w.cell] if critic else 0.0                       # the critic guesses what is still to come
            for s, a, r, end in reversed(w.segment):
                G = r + GAMMA * (0.0 if end else G)
                advantage = G - old_V[s] if critic else G
                p = 1 / (1 + math.exp(-old_theta[s]))
                d_theta[s] += advantage * (a - p) - ENTROPY * old_theta[s] * p * (1 - p)
                d_V[s] += advantage
                count[s] += 1
            w.segment = []
        for s in range(CELLS):
            if count[s]:
                theta[s] = min(12.0, max(-12.0, theta[s] + ACTOR_RATE * d_theta[s]))
                V[s] += min(CRITIC_RATE, 1 / count[s]) * d_V[s]

    for t in range(ticks):
        for i, w in enumerate(workers):
            if t < w.wait:                                             # A3C workers start at different times
                continue
            policy = w.copy[0] if method == "A3C" else theta
            a = int(u[t][i][0] < 1 / (1 + math.exp(-policy[w.cell])))
            right = 1 - a if u[t][i][1] < SLIP else a
            new = w.cell + (1 if right else -1)
            end = new in (0, CELLS - 1)
            w.segment.append((w.cell, a, (SNACK if new == 0 else FEAST if end else 0) + luck[t][i], end))
            w.cell = START if end else new
            if method == "REINFORCE" and (end or len(w.segment) > 300):
                learn([w], theta, V)                                   # only a finished walk has a return
            elif method == "A3C" and len(w.segment) >= N_STEPS:
                learn([w], *w.copy)                                    # report at once, then fetch a fresh copy
                w.copy = (theta[:], V[:])
        if method == "A2C" and (t + 1) % N_STEPS == 0:
            learn(workers, theta, V)                                   # wait for everybody, one joint update
        if (t + 1) % (ticks // 40) == 0:
            snapshots.append(theta[:])
    return true_value(sigmoid(np.array(snapshots)))[:, START], np.array(theta), np.array(V)


# --- compute ------------------------------------------------------------
best = np.ones(CELLS)
for _ in range(10):                                                    # policy iteration for the best possible
    v = true_value(best)
    v[0], v[-1] = SNACK / GAMMA, FEAST / GAMMA
    best[1:-1] = v[2:] >= v[:-2]
v_best = true_value(best)
rng = np.random.default_rng(SEED)
results = {m: [train(m, rng) for _ in range(RUNS)] for m in ("REINFORCE", "A2C", "A3C")}

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 9), layout="constrained")
inner = np.arange(1, CELLS - 1)
_, theta, V = results["A2C"][0]
top.bar(inner, sigmoid(theta)[inner], label="actor: P(go right)")
top.axhline(0.5, color="0.5", ls="--", lw=1)
top.set(title="one A2C run after training: the actor", ylim=(0, 1.05), xlabel="position (snack at 0, feast at 14)")
middle.plot(inner, V[inner], "o-", color="C6", label="critic's estimate")
middle.plot(inner, true_value(sigmoid(theta))[inner], "k--", label="true value of this actor")
middle.plot(inner, v_best[inner], ":", color="C2", label="best policy")
middle.set(title="the critic", xlabel="position", ylim=(0, 1.05))
middle.legend()
print(f"best possible return     {v_best[START]:.3f}")
for (name, runs), color in zip(results.items(), ["C3", "C0", "C4"]):
    history = np.mean([r[0] for r in runs], 0)
    bottom.plot(np.linspace(0, TOTAL, len(history)), history, color=color, label=name)
    half = history[len(history) // 2]
    print(f"{name:<25}{half:.3f} halfway, {history[-1]:.3f} at the end")
bottom.axhline(v_best[START], color="C2", ls=":")
bottom.set(title=f"expected return, mean of {RUNS} runs", xlabel="steps of all workers together", ylim=(0.1, 0.72))
bottom.legend()
plt.show()
