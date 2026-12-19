"""PPO on a one-dimensional task: what the clipped objective does.

A Gaussian policy picks one number and gets the reward of a bumpy curve. Every batch is reused for
several gradient steps, once with PPO's clipped objective and once without the fence.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CLIP = 0.2             # fence around the old policy: ratio stays useful in [1 - CLIP, 1 + CLIP]
EPOCHS = 10            # gradient steps per batch, 1 to 30
LEARNING_RATE = 0.03   # of Adam, 0.005 to 0.2
BATCH = 64
ITERATIONS = 40
SNAPSHOTS = [0, 3, 6, 10]   # iterations whose policy is drawn
SEED = 2


def reward(a):
    return np.exp(-(a - 2) ** 2 / 0.8) + 0.5 * np.exp(-(a + 1.8) ** 2 / 0.3)


def log_prob(a, mu, log_sigma):
    """Log-density of the Gaussian policy (without the constant)."""
    return -0.5 * ((a - mu) / np.exp(log_sigma)) ** 2 - log_sigma


def expected_reward(mu, log_sigma):
    z = np.linspace(-3, 3, 61)
    weight = np.exp(-z**2 / 2)
    return np.sum(reward(mu + np.exp(log_sigma) * z) * weight) / weight.sum()


def kl(old, new):
    """How far the policy moved: KL divergence between two Gaussians given as (mu, log sigma)."""
    s0, s1 = np.exp(old[1]), np.exp(new[1])
    return np.log(s1 / s0) + (s0**2 + (old[0] - new[0]) ** 2) / (2 * s1**2) - 0.5


def clipped_objective(r, advantage):
    return np.minimum(r * advantage, np.clip(r, 1 - CLIP, 1 + CLIP) * advantage)


def train(clip, rng):
    theta = np.array([-0.2, np.log(0.8)])           # mu and log sigma of the policy
    m, v, t = np.zeros(2), np.zeros(2), 0           # Adam's memory
    policies, kls = [theta.copy()], []
    for _ in range(ITERATIONS):
        old = theta.copy()
        a = old[0] + np.exp(old[1]) * rng.normal(size=BATCH)     # fresh data from the current policy
        R = reward(a)
        advantage = (R - R.mean()) / (R.std() or 1)              # better or worse than average?
        for _ in range(EPOCHS):                                  # reuse the same batch
            ratio = np.exp(log_prob(a, *theta) - log_prob(a, *old))
            if clip:   # beyond the fence, in the helpful direction, the objective is flat: gradient 0
                active = np.where(advantage > 0, ratio < 1 + CLIP, ratio > 1 - CLIP)
            else:
                active = np.ones(BATCH, bool)
            z = (a - theta[0]) / np.exp(theta[1])
            grad_log_prob = np.array([z / np.exp(theta[1]), z**2 - 1])        # d/d mu, d/d log sigma
            grad = (active * ratio * advantage * grad_log_prob).mean(axis=1)
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            theta += LEARNING_RATE * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            theta[1] = np.clip(theta[1], np.log(0.02), np.log(3))
        policies.append(theta.copy())
        kls.append(kl(old, theta))
    return np.array(policies), np.array(kls)


# --- compute ------------------------------------------------------------
results = {"PPO-clip": train(True, np.random.default_rng(SEED)),
           "unclipped": train(False, np.random.default_rng(SEED))}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(10, 9.5), height_ratios=[0.8, 1, 1], layout="constrained")
r = np.linspace(0, 2, 200)
for ax, A in zip(axes[0], [1, -1]):
    ax.plot(r, r * A, "--", color="0.6", label="unclipped: r · Â")
    ax.plot(r, clipped_objective(r, A), lw=2.5, label="clipped")
    ax.axvspan(1 - CLIP, 1 + CLIP, color="C3", alpha=0.15, label="fence 1 ± ε")
    ax.set(title=f"objective of one {'good' if A > 0 else 'bad'} action, Â = {A:+d}",
           xlabel="ratio r = new / old probability")
    ax.legend(loc="lower right" if A > 0 else "upper right")

grid = np.linspace(-4, 4, 800)
for i, (ax, (name, (policies, kls))) in enumerate(zip(axes[1], results.items())):
    ax.plot(grid, reward(grid), color="C2", lw=2, label="reward(a)")
    for k, snapshot in enumerate(s for s in SNAPSHOTS if s <= ITERATIONS):
        mu, log_sigma = policies[snapshot]
        ax.plot(grid, 0.5 * np.exp(log_prob(grid, mu, log_sigma) + log_sigma), color=f"C{i}",
                alpha=0.3 + 0.7 * k / len(SNAPSHOTS), label=f"policy, iteration {snapshot}")
    ax.set(title=f"{name}: policies, scaled to equal height", xlabel="action a")
    ax.legend(loc="upper left")
    axes[2, 0].plot([expected_reward(*p) for p in policies], color=f"C{i}", label=name)
    axes[2, 1].semilogy(np.arange(1, ITERATIONS + 1), np.maximum(kls, 1e-6), color=f"C{i}", label=name)
axes[2, 0].axhline(reward(grid).max(), color="k", ls="--", lw=1, label="best possible")
axes[2, 0].set(title="expected reward of the policy", xlabel="iteration", ylim=(0, 1.1))
axes[2, 1].set(title="how far one batch moved the policy", xlabel="iteration", ylabel="KL(old ‖ new)")
axes[2, 0].legend(loc="lower right")
axes[2, 1].legend()

print(f"{'':<12}{'policy mu, sigma':>18}{'expected reward':>17}{'mean KL':>10}{'largest KL':>12}")
for name, (policies, kls) in results.items():
    mu, log_sigma = policies[-1]
    print(f"{name:<12}{mu:>10.2f}, {np.exp(log_sigma):.3f} {expected_reward(mu, log_sigma):>16.3f}"
          f"{kls.mean():>10.3f}{kls.max():>12.3f}")
plt.show()
