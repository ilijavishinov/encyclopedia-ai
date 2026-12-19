"""Hidden Markov model: the occasionally dishonest casino.

A casino secretly switches between a fair and a loaded die. From the rolls alone,
forward-backward and the Viterbi algorithm work out when the loaded die was used.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FAIR_TO_LOADED = 0.03   # chance of switching after a roll with the fair die
LOADED_TO_FAIR = 0.08   # chance of switching back
P_SIX = 0.5             # chance of a six with the loaded die (fair: 1/6)
T = 160                 # number of rolls
SEED = 7

A = np.array([[1 - FAIR_TO_LOADED, FAIR_TO_LOADED],    # transition probabilities,
              [LOADED_TO_FAIR, 1 - LOADED_TO_FAIR]])   # state 0 = fair, 1 = loaded
B = np.array([[1 / 6] * 6,                             # probability of rolling 1 ... 6
              [(1 - P_SIX) / 5] * 5 + [P_SIX]])
START = np.array([0.5, 0.5])                           # the model's first guess


def play(rng):
    """The casino always opens with the fair die. Rolls are stored as 0 ... 5."""
    states = [0]
    for _ in range(T - 1):
        states.append(rng.choice(2, p=A[states[-1]]))
    return np.array(states), np.array([rng.choice(6, p=B[s]) for s in states])


def forward_backward(rolls):
    """P(state at t | all rolls) and log P(rolls). Rescaling every step avoids tiny numbers."""
    alpha, beta, scale = np.zeros((T, 2)), np.ones((T, 2)), np.zeros(T)
    for t in range(T):                                  # alpha: evidence up to now
        a = B[:, rolls[t]] * (START if t == 0 else alpha[t - 1] @ A)
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    for t in range(T - 2, -1, -1):                      # beta: evidence still to come
        beta[t] = A @ (B[:, rolls[t + 1]] * beta[t + 1]) / scale[t + 1]
    return alpha * beta, np.log(scale).sum()


def viterbi(rolls):
    """The single most likely path: same recursion with max instead of sum, then walk back."""
    score = np.log(START) + np.log(B[:, rolls[0]])
    came_from = []
    for x in rolls[1:]:
        options = score[:, None] + np.log(A)            # options[i, j]: best path to i, then i -> j
        came_from.append(options.argmax(0))
        score = options.max(0) + np.log(B[:, x])
    path = [score.argmax()]
    for back in reversed(came_from):
        path.append(back[path[-1]])
    return np.array(path[::-1])


# --- compute ------------------------------------------------------------
truth, rolls = play(np.random.default_rng(SEED))
posterior, log_likelihood = forward_backward(rolls)
p_loaded = posterior[:, 1]
path = viterbi(rolls)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(9, 6.5), sharex=True, height_ratios=[1.6, 0.4, 0.4, 2],
                       layout="constrained")
t = np.arange(1, T + 1)
six = rolls == 5
ax[0].plot(t[~six], rolls[~six] + 1, ".", color="0.6")
ax[0].plot(t[six], rolls[six] + 1, "o", ms=5, color="C7", label="sixes")
ax[0].set(title="what we see: the rolls", yticks=range(1, 7), ylim=(0.5, 6.8), xlim=(0.5, T + 0.5))
for a, states, title in [(ax[1], truth, "hidden truth (green = fair, red = loaded)"),
                         (ax[2], path, "Viterbi: most likely path")]:
    for state, color in [(0, "C2"), (1, "C7")]:
        a.bar(t[states == state], 1, width=1, color=color, alpha=0.8)
    a.set(title=title, yticks=[], ylim=(0, 1))
    a.grid(False)
ax[3].fill_between(t, p_loaded, color="C1", alpha=0.2)
ax[3].plot(t, p_loaded, color="C1", lw=2, label="posterior P(loaded | all rolls)")
ax[3].step(t, truth, "k:", where="mid", lw=1, label="truth")
ax[3].axhline(0.5, color="0.7", lw=1)
ax[3].set(title="forward–backward", xlabel="roll t", ylim=(-0.03, 1.2), yticks=[0, 0.5, 1])
ax[3].legend(loc="upper right", ncols=2)

print(f"Viterbi accuracy       {np.mean(path == truth):.1%}")
print(f"posterior accuracy     {np.mean((p_loaded > 0.5) == truth):.1%}")
print(f"time loaded (truth)    {truth.mean():.1%}")
print(f"log P(rolls)           {log_likelihood:.1f}")
plt.show()
