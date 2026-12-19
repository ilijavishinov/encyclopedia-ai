"""Evals for agents: trajectories, tool calls and long-horizon success.

Simulates agent episodes in which one unrecovered error ends the run, and shows
how pass@1, pass@k (any success) and pass^k (all succeed) decay with task length.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
STEP_SUCCESS = 0.97  # chance that one tool call is correct on a task of average difficulty
RECOVERY = 0.3       # share of errors the agent notices and repairs
STEPS = 20           # task length n
K = 4                # trials per task
SEED = 3

EPISODES, TASKS = 24, 400   # episodes to draw, tasks to average over
rng = np.random.default_rng(SEED)


def step_success(difficulty):
    """Tasks differ: difficulty shifts the success probability on the logit scale."""
    logit = np.log(STEP_SUCCESS / (1 - STEP_SUCCESS)) - difficulty
    return 1 / (1 + np.exp(-logit))


def run_episodes(difficulty):
    """One row per episode, one column per step: 0 correct, 1 recovered, 2 fatal, 3 not reached."""
    shape = (len(difficulty), STEPS)
    error = rng.random(shape) >= step_success(difficulty)[:, None]
    recovered = rng.random(shape) < RECOVERY
    fatal = error & ~recovered
    after_fatal = (fatal.cumsum(axis=1) - fatal) > 0
    return np.select([after_fatal, fatal, error], [3, 2, 1], 0)


def pass_rates(n, k):
    """pass@1, pass@k and pass^k for tasks of n steps, averaged over tasks of different difficulty."""
    s = q_task ** n                      # success of one attempt at each task: every step must work
    return np.mean([s, 1 - (1 - s) ** k, s ** k], axis=1)


def horizon():
    """Task length with 50% success, by bisection (success falls steadily with length)."""
    low, high = 0.0, 1e5
    if pass_rates(high, 1)[0] > 0.5:
        return np.inf
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if pass_rates(middle, 1)[0] > 0.5 else (low, middle)
    return low


def estimate_pass_hat_k(successes, runs, k):
    """Unbiased estimate of s^k from a finite number of runs: C(c, k) / C(m, k)."""
    i = np.arange(k)
    return np.prod(np.maximum(successes[:, None] - i, 0) / (runs - i), axis=1)


# --- compute ------------------------------------------------------------
p_task = step_success(rng.normal(0, 0.5, TASKS))
q_task = p_task + (1 - p_task) * RECOVERY       # a step works directly or after a repair
grid = run_episodes(rng.normal(0, 0.5, EPISODES))
success = ~(grid == 2).any(axis=1)

lengths = np.logspace(0, 3, 121)
curves = np.array([pass_rates(n, K) for n in lengths])
pass_1, pass_any, pass_all = pass_rates(STEPS, K)
n50 = horizon()

# what a real eval does: run every task 10 times and count the successes
counts = rng.binomial(10, q_task ** STEPS)
measured = estimate_pass_hat_k(counts, 10, K).mean()

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
colors = ["C2", "C3", "C7", "0.9"]
top.pcolormesh(np.arange(STEPS + 1), np.arange(EPISODES + 1), grid, cmap=ListedColormap(colors),
               vmin=0, vmax=3, edgecolor="white", lw=0.5)
for e, ok in enumerate(success):
    top.text(STEPS * 1.01, e + 0.5, "✓" if ok else "✗", va="center", color="C5" if ok else "C7", fontsize=9)
for color, label in zip(colors, ["correct call", "error, recovered", "unrecovered error", "not reached"]):
    top.plot([], [], "s", color=color, label=label)
top.invert_yaxis()
top.grid(False)
top.xaxis.get_major_locator().set_params(integer=True)
top.set(title=f"{EPISODES} episodes", xlabel="step", ylabel="episode", yticks=[])
top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncols=4)

labels = ["pass@1 (one attempt)", f"pass@{K} (any of {K} succeeds)", f"pass^{K} (all {K} succeed)"]
for curve, color, label in zip(curves.T, ["C0", "C2", "C6"], labels):
    ax.plot(lengths, curve, color=color, label=label)
ax.axhline(0.5, color="0.6", ls="--", lw=1)
ax.axvline(STEPS, color="0.4", ls=":", label="your task length")
if 1 <= n50 <= 1000:
    ax.plot(n50, 0.5, "o", color="C0")
    ax.annotate(f"50% horizon: {n50:.0f} steps", (n50, 0.5), xytext=(8, 6), textcoords="offset points")
ax.set(xscale="log", xlabel="task length (steps)", ylabel="success rate", ylim=(0, 1.03))
ax.legend(loc="lower left" if n50 > 100 else "upper right")

print(f"single-step accuracy    {p_task.mean():.1%}")
print(f"pass@1                  {pass_1:.1%}")
print(f"pass@{K:<19}{pass_any:.1%}")
print(f"pass^{K:<19}{pass_all:.1%}   (estimated from 10 runs per task: {measured:.1%})")
print("50% horizon             " + (f"{n50:.0f} steps" if np.isfinite(n50) else "more than 100,000 steps"))
print(f"episodes that succeed   {success.sum()} of {EPISODES}")
plt.show()
