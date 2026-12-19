"""GRPO: reinforcement learning that grades on a curve.

A toy policy picks one of six solution strategies for easy, medium and hard problems.
Every answer is checked (right or wrong) and compared with its group of attempts.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALGORITHM = "GRPO"    # GRPO, Dr. GRPO, REINFORCE
GROUP = 8             # G: answers sampled per problem, 2 to 32
KL_WEIGHT = 0.02      # beta: penalty for drifting away from the reference model
LEARNING_RATE = 0.3
STEPS = 300
PROBLEMS = 12         # problems per step, 4 of each type
SEED = 0

TYPES = ["easy", "medium", "hard"]
# SUCCESS[s, t]: how often strategy s solves a problem of type t
SUCCESS = np.array([[0.90, 0.35, 0.05], [0.85, 0.55, 0.15], [0.80, 0.70, 0.35],
                    [0.60, 0.45, 0.40], [0.30, 0.20, 0.10], [0.95, 0.25, 0.02]])
K = len(SUCCESS)
REFERENCE = np.tile([0.6, 0, -0.2, 0, 0.6, 0.8], (3, 1))     # logits of the starting policy per type


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def advantages(rewards, algorithm):
    """How much each answer should be reinforced."""
    if algorithm == "REINFORCE":
        return rewards                                        # no baseline: every success is pushed up
    centred = rewards - rewards.mean()                        # better or worse than the group?
    return centred if algorithm == "Dr. GRPO" else centred / (rewards.std() + 1e-4)


def kl_to_reference(policy):
    return (policy * np.log(policy / softmax(REFERENCE))).sum(1)


def train(algorithm, rng):
    """Policy gradient. One update per sample, so the clipping of PPO never becomes active."""
    logits, history = REFERENCE.copy(), []
    for _ in range(STEPS):
        policy = softmax(logits)
        gradient, no_signal = np.zeros_like(logits), 0
        for problem in range(PROBLEMS):
            t = problem % 3
            answers = rng.choice(K, GROUP, p=policy[t])
            rewards = (rng.random(GROUP) < SUCCESS[answers, t]).astype(float)        # the verifier
            adv = advantages(rewards, algorithm)
            no_signal += rewards.std() == 0                   # all right or all wrong
            # gradient of log policy(s) with respect to the logits is (one-hot of s) - policy
            gradient[t] += adv @ (np.eye(K)[answers] - policy[t]) / (GROUP * PROBLEMS / 3)
        kl = kl_to_reference(policy)[:, None]
        gradient -= KL_WEIGHT * policy * (np.log(policy / softmax(REFERENCE)) - kl)
        logits = logits + LEARNING_RATE * gradient
        accuracy = (softmax(logits) * SUCCESS.T).sum(1).mean()
        history.append((accuracy, no_signal / PROBLEMS))
    return softmax(logits), np.array(history), (t, answers, rewards, adv)


# --- train --------------------------------------------------------------
rng = np.random.default_rng(SEED)
policy, history, (last_type, answers, rewards, adv) = train(ALGORITHM, rng)
averages = {name: np.mean([train(name, rng)[1][:, 0] for _ in range(5)], axis=0)
            for name in ("GRPO", "Dr. GRPO", "REINFORCE")}
best_possible = SUCCESS.max(0).mean()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 9.5), height_ratios=[1.5, 1, 1.1], layout="constrained")
steps = np.arange(1, STEPS + 1)
ax[0].plot(steps, history[:, 1], "C3", lw=1, alpha=0.5,
           label="groups without signal (all right or all wrong)")
for (name, curve), style in zip(averages.items(), ["--", "-.", ":"]):
    ax[0].plot(steps, curve, style, color="0.45", label=f"{name}, mean of 5 runs")
ax[0].plot(steps, history[:, 0], "C0", lw=2.5, label=f"this run: {ALGORITHM}")
ax[0].axhline(best_possible, color="C2", ls="--", label="best possible")
ax[0].set(title="expected accuracy of the policy", xlabel="RL step", ylabel="fraction", xlim=(0, STEPS),
          ylim=(0, 1))
ax[0].legend(ncols=2, loc="upper right")

ax[1].bar(range(GROUP), adv, 0.7, color=["C5" if a > 0 else "C7" for a in adv])
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(title=f"the last group (a {TYPES[last_type]} problem): reward relative to the group",
          ylabel="advantage")
ax[1].set_xticks(range(GROUP), [f"{'✓' if r else '✗'}\nS{a + 1}" for r, a in zip(rewards, answers)])
for t, (name, color) in enumerate(zip(TYPES, ["C0", "C2", "C3"])):
    ax[2].bar(np.arange(K) - 0.27 + 0.27 * t, policy[t], 0.25, color=color,
              label=f"{name} problems (best: S{SUCCESS[:, t].argmax() + 1})")
ax[2].set(title="learned policy", ylabel="probability", ylim=(0, 1))
ax[2].set_xticks(range(K), [f"S{s + 1}" for s in range(K)])
ax[2].legend()

start = (softmax(REFERENCE) * SUCCESS.T).sum(1).mean()
print(f"expected accuracy      {start:.1%} at the start, "
      f"{history[-1, 0]:.1%} after {STEPS} steps with {ALGORITHM}")
print(f"best achievable        {best_possible:.1%}")
print(f"groups without signal  {history[:, 1].mean():.0%} (mean over training)")
print(f"KL to the reference    {kl_to_reference(policy).mean():.3f}")
for name, curve in averages.items():
    at = [k for k in (50, 100, STEPS) if k <= STEPS]
    print(f"{name:<22} " + ", ".join(f"{curve[k - 1]:.1%} at step {k}" for k in at) + "   (mean of 5 runs)")
plt.show()
