"""REINFORCE on a bandit, with and without a baseline.

Five slot machines with unknown average rewards. The policy is a softmax over preferences, and
every pull nudges the preferences along a noisy estimate of the policy gradient.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LEARNING_RATE = 0.1
REWARD_OFFSET = 5      # 5 = all rewards positive, 0 = centred around 0
REWARD_NOISE = 1.0     # standard deviation of the rewards, 0 to 3
PULLS = 1500
RUNS = 30              # independent learners, averaged in the curves
SEED = 1

MEANS = np.array([0.2, 1.0, 0.5, -0.3, 0.7]) + REWARD_OFFSET   # true mean reward per arm
BEST = MEANS.argmax()


def softmax(theta):
    e = np.exp(theta - theta.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def reinforce(use_baseline, rng):
    """All runs learn side by side: theta has one row per run and one column per arm."""
    theta = np.zeros((RUNS, len(MEANS)))
    baseline = np.full(RUNS, float(REWARD_OFFSET))          # running average of the rewards
    rows = np.arange(RUNS)
    expected_reward, gradient_size = np.zeros(PULLS), np.zeros(PULLS)
    for t in range(PULLS):
        pi = softmax(theta)
        u = rng.random((RUNS, 1))
        arm = np.minimum((pi.cumsum(axis=1) < u).sum(axis=1), len(MEANS) - 1)   # sample from pi
        reward = MEANS[arm] + REWARD_NOISE * rng.normal(size=RUNS)

        grad_log_pi = -pi                                   # d log pi(arm) / d theta = 1[arm] - pi
        grad_log_pi[rows, arm] += 1
        advantage = reward - baseline if use_baseline else reward
        gradient = advantage[:, None] * grad_log_pi
        theta += LEARNING_RATE * gradient
        baseline += 0.05 * (reward - baseline)

        expected_reward[t] = (softmax(theta) @ MEANS).mean()
        gradient_size[t] = (gradient**2).sum(axis=1).mean()
    return softmax(theta), expected_reward, gradient_size


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
results = {"with baseline": reinforce(True, rng), "without baseline": reinforce(False, rng)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["one run", "best arm"], ["reward", "gradient"]], figsize=(10, 7),
                             layout="constrained")
arms = np.arange(len(MEANS))
for i, (name, (policy, reward, size)) in enumerate(results.items()):
    color = f"C{i}"
    ax["one run"].bar(arms + 0.36 * i - 0.18, policy[0], 0.34, color=color, label=name)
    ax["best arm"].plot(np.sort(policy[:, BEST])[::-1], "o-", ms=4, color=color, label=name)
    ax["reward"].plot(reward, color=color, label=name)
    smooth = np.convolve(size, np.ones(50) / 50, mode="valid")
    ax["gradient"].semilogy(np.arange(len(smooth)) + 25, smooth, color=color, label=name)
names = [f"arm {a + 1}\nμ = {MEANS[a]:.1f}" + (" ★" if a == BEST else "") for a in arms]
ax["one run"].set(title="final policy of the first run", ylabel="probability", ylim=(0, 1.2),
                  xticks=arms, xticklabels=names)
ax["best arm"].set(title="probability of the best arm (★) in every run", xlabel="run (sorted)")
ax["reward"].axhline(MEANS.max(), color="k", ls="--", lw=1.2, label="best arm")
ax["reward"].set(title=f"expected reward, average of {RUNS} runs", xlabel="pulls", ylabel="reward")
ax["gradient"].set(title="size of the gradient estimate (moving average)", xlabel="pulls",
                   ylabel="E‖gradient‖²")
for a in ax.values():
    a.legend()

print(f"{'':<18}{'P(best arm)':>12}{'reward':>9}{'E|g|^2 first 100':>18}{'last 100':>10}")
for name, (policy, reward, size) in results.items():
    print(f"{name:<18}{policy[:, BEST].mean():>12.1%}{reward[-1]:>9.3f}"
          f"{size[:100].mean():>18.3f}{size[-100:].mean():>10.3f}")
print(f"best possible reward {MEANS.max():.3f}")
plt.show()
