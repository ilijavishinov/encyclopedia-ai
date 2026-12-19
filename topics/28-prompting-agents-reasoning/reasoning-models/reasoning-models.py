"""Reasoning models in miniature: learning how long to think.

A tiny policy decides, thought by thought, whether to think on, to check its work, or to answer.
It is trained by reinforcement learning and sees only whether the final answer was right.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
COST = 0.005       # price of one thought, in rewards (0 to 0.06)
SLIP = 0.08        # chance that a thought contains a slip
CHECK_FINDS = 0.9  # chance that a check finds it
UPDATES = 600
SEED = 1

HARDEST = 12       # problems need 1 to 12 thoughts
LIMIT = 60         # an attempt ends after 60 thoughts
GUESS = 0.4        # answering early: chance to guess one missing thought
GROUP, PROBLEMS = 16, 8  # attempts per problem, problems per update
LEARNING_RATE = 8.0
THINK, CHECK, ANSWER = 0, 1, 2


def probabilities(theta):
    """Softmax over the three actions in every state (thoughts missing, thoughts not yet checked)."""
    w = np.exp(theta)
    w[0, :, THINK] = 0   # nothing left to think about
    w[:, 0, CHECK] = 0   # nothing left to check
    return w / w.sum(-1, keepdims=True)


def attempts(P, need, rng):
    """Run many attempts side by side. need[i] = thoughts that problem i needs."""
    n = len(need)
    missing, unchecked = need.copy(), np.zeros(n, int)
    open_slip, hidden_slip = np.zeros(n, bool), np.zeros(n, bool)
    alive, right, length = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
    score = np.zeros((n, *P.shape))      # gradient of log pi, summed over each attempt
    for _ in range(LIMIT):
        i = np.flatnonzero(alive)
        if len(i) == 0:
            break
        m, u = missing[i], unchecked[i]
        p = P[m, u]
        action = (rng.random(len(i))[:, None] > p.cumsum(1)[:, :2]).sum(1)
        score[i, m, u] -= p
        score[i, m, u, action] += 1
        length[i] += 1

        t = i[action == THINK]
        missing[t] -= 1
        unchecked[t] += 1
        open_slip[t] |= rng.random(len(t)) < SLIP

        c = i[action == CHECK]
        found = open_slip[c] & (rng.random(len(c)) < CHECK_FINDS)
        missing[c[found]] += unchecked[c[found]]      # go back and write this part again
        hidden_slip[c] |= open_slip[c] & ~found       # missed, and never looked at again
        open_slip[c] = False
        unchecked[c] = 0

        a = i[action == ANSWER]
        lucky = rng.random(len(a)) < GUESS ** missing[a]
        right[a] = lucky & ~open_slip[a] & ~hidden_slip[a]
        alive[a] = False
    return right, length, score


def evaluate(P, n, rng, trials=1500):
    right, length, _ = attempts(P, np.full(trials, n), rng)
    return right.mean(), length.mean()


# --- train --------------------------------------------------------------
rng = np.random.default_rng(SEED)
theta = np.zeros((HARDEST + 1, HARDEST + 1, 3))
theta[..., THINK], theta[..., CHECK] = 1.4, -1.2       # habits before training: rarely checks
kinds, history, marks = [2, 6, 12], [], range(0, UPDATES + 1, max(1, UPDATES // 24))
for update in range(UPDATES + 1):
    P = probabilities(theta)
    if update in marks:
        history.append([evaluate(P, n, rng) for n in kinds])
    need = np.repeat(rng.integers(1, HARDEST + 1, PROBLEMS), GROUP)
    right, length, score = attempts(P, need, rng)
    reward = right - COST * length
    by_problem = reward.reshape(PROBLEMS, GROUP)
    advantage = (by_problem - by_problem.mean(1, keepdims=True)).ravel()  # better than the group?
    theta += LEARNING_RATE * np.tensordot(advantage, score, 1) / len(need)
history = np.array(history)            # time, kind of problem, (accuracy, length)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
for k, (n, color) in enumerate(zip(kinds, ["C2", "C0", "C1"])):
    ax[0, 0].plot(marks, history[:, k, 0], color=color, label=f"needs {n} thoughts")
    ax[0, 1].plot(marks, history[:, k, 1], color=color)
ax[0, 0].set(title="right answers", xlabel="updates", ylim=(0, 1.02))
ax[0, 1].set(title="thoughts per answer (never rewarded)", xlabel="updates", ylim=(0, None))
ax[0, 0].legend()
P = probabilities(theta)
for a, action, name in [(ax[1, 0], CHECK, "chance to check"), (ax[1, 1], ANSWER, "chance to answer")]:
    possible = np.add.outer(range(HARDEST + 1), range(HARDEST + 1)) <= HARDEST
    shown = np.where(possible, P[..., action], np.nan)
    image = a.imshow(shown, origin="lower", cmap="Blues", vmin=0, vmax=1)
    a.set(title=f"learned policy: {name}", xlabel="thoughts since the last check", ylabel="thoughts missing")
    a.grid(False)
    fig.colorbar(image, ax=a)

print(f"{'problem needs':<16}right before  right after  length before  length after")
for k, n in enumerate(kinds):
    (a0, l0), (a1, l1) = history[0, k], history[-1, k]
    print(f"{n:>2} thoughts    {a0:>12.0%}{a1:>13.0%}{l0:>15.1f}{l1:>14.1f}")
q = (1 - SLIP) ** 12
print(f"\n12 thoughts in a row without a slip    {q:.0%}")
print(f"the same after one passed check        {q / (q + (1 - q) * (1 - CHECK_FINDS)):.0%}")
plt.show()
