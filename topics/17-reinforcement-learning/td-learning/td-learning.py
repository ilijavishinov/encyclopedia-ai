"""TD(0), Monte Carlo and TD(λ) on Sutton's random walk.

Five states A to E in a row, start in C, step left or right at random, reward 1 only for leaving on
the right. All three methods learn the state values from the same walks.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALPHA = 0.1      # step size, 0.01 to 0.5
LAMBDA = 0.6     # trace decay of TD(λ), 0 to 1
EPISODES = 100
RUNS = 20        # independent repetitions, averaged in the error plot
SEED = 1

N_STATES = 5                                  # states 1..5; 0 and 6 are the exits, with value 0
TRUE_VALUES = np.arange(1, N_STATES + 1) / 6  # chance of leaving on the right
METHODS = {"TD(0)": "C0", "Monte Carlo": "C1", "TD(λ)": "C2"}


def random_walk(rng):
    """One episode: the visited states and the reward after each step."""
    path = [3]
    while 1 <= path[-1] <= N_STATES:
        path.append(path[-1] + rng.choice([-1, 1]))
    rewards = np.zeros(len(path) - 1)
    rewards[-1] = path[-1] == N_STATES + 1
    return path, rewards


def td0(V, path, rewards):
    """After every step, move V(s) toward reward + V(next state)."""
    for s, s2, r in zip(path, path[1:], rewards):
        V[s] += ALPHA * (r + V[s2] - V[s])


def monte_carlo(V, path, rewards):
    """Wait for the end, then move every visited state toward what really happened."""
    G = rewards.sum()                         # no discounting, and only the last reward can be 1
    for s in path[:-1]:
        V[s] += ALPHA * (G - V[s])


def td_lambda(V, path, rewards):
    """Like TD(0), but each surprise also corrects the states visited shortly before."""
    trace = np.zeros_like(V)
    for s, s2, r in zip(path, path[1:], rewards):
        surprise = r + V[s2] - V[s]
        trace *= LAMBDA
        trace[s] += 1
        V += ALPHA * surprise * trace


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
updates = {"TD(0)": td0, "Monte Carlo": monte_carlo, "TD(λ)": td_lambda}
errors = {name: np.zeros((RUNS, EPISODES)) for name in METHODS}
first_run = {}
for run in range(RUNS):
    values = {name: np.r_[0, np.full(N_STATES, 0.5), 0] for name in METHODS}   # first guess: 0.5
    for episode in range(EPISODES):
        path, rewards = random_walk(rng)
        for name, update in updates.items():
            update(values[name], path, rewards)
            errors[name][run, episode] = np.sqrt(np.mean((values[name][1:-1] - TRUE_VALUES) ** 2))
    if run == 0:
        first_run = values

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
left.plot(TRUE_VALUES, "k--", lw=2, label="true values")
for name, color in METHODS.items():
    label = f"{name}, λ = {LAMBDA}" if name == "TD(λ)" else name
    left.plot(first_run[name][1:-1], "o-", color=color, label=label)
    right.plot(np.arange(1, EPISODES + 1), errors[name].mean(axis=0), color=color, lw=2, label=label)
left.set(title=f"value estimates of one run after {EPISODES} episodes", xticks=range(N_STATES),
         xticklabels="ABCDE", xlabel="state", ylabel="V(s)")
left.legend()
right.set(title=f"error, average of {RUNS} runs (α = {ALPHA})", xlabel="episodes",
          ylabel="RMS error of the five values", ylim=(0, None))
right.legend(ncols=3, loc="lower center")

print(f"values of one run; error = mean of {RUNS} runs over the last 10 episodes")
print(f"{'':<13}" + "".join(f"{state:>8}" for state in "ABCDE") + "   RMS error")
print(f"{'true values':<13}" + "".join(f"{v:8.3f}" for v in TRUE_VALUES))
for name in METHODS:
    row = "".join(f"{v:8.3f}" for v in first_run[name][1:-1])
    print(f"{name:<13}{row}   {errors[name][:, -10:].mean():.4f}")
plt.show()
