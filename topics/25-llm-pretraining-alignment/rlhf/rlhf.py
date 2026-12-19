"""RLHF and DPO: learning from comparisons.

Fits a reward model to simulated human comparisons of 12 candidate answers, computes the
best policy with a KL leash, shows reward hacking, and trains DPO on the same comparisons.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
COMPARISONS = 400
LABELLER_BIAS = 2.5    # how much labellers overrate answer #1, which is below average
BETA = 0.5             # strength of the KL leash, 0.02 to 5
DPO_STEPS = 3000
SEED = 14

# the 12 candidate answers of the page: true quality and log-probability under the reference model
TRUE_REWARD = np.array([-0.205, -0.411, 0.118, 0.648, 1.390, 0.994, 0.384, 1.656, -2.046, 0.180, 1.250,
                        0.763])
REF_LOGITS = np.array([0.012, 1.034, -0.222, 0.977, -0.916, -0.513, -0.099, 0.536, -1.346, -0.419, -0.196,
                       -0.384])
OVERRATED = 0
K = len(TRUE_REWARD)
rng = np.random.default_rng(SEED)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


reference = softmax(REF_LOGITS)


def collect():
    """Labellers compare two answers of the reference model; the Bradley-Terry rule says who wins."""
    perceived = TRUE_REWARD.copy()
    perceived[OVERRATED] += LABELLER_BIAS
    pairs = []
    while len(pairs) < COMPARISONS:
        a, b = rng.choice(K, 2, p=reference)
        if a != b:
            a_wins = rng.random() < sigmoid(perceived[a] - perceived[b])
            pairs.append((a, b) if a_wins else (b, a))
    return np.array(pairs).T                     # winners, losers


def fit_reward_model(steps=300):
    """Logistic regression: raise winners and lower losers until the predicted win rates fit."""
    r = np.zeros(K)
    for _ in range(steps):
        surprise = 1 - sigmoid(r[win] - r[lose])
        r += 0.5 * K * (np.bincount(win, surprise, K) - np.bincount(lose, surprise, K)) / COMPARISONS
        r -= r.mean()                            # only differences matter
    return r


def best_policy(reward, beta):
    """Exact maximum of E[reward] - beta KL(policy || reference)."""
    return softmax(REF_LOGITS + reward / beta)


def train_dpo(steps, beta):
    """Gradient descent on the DPO loss. It never sees a reward model."""
    logits = REF_LOGITS.copy()
    rate = 0.5 / beta**2                         # makes training equally fast for every beta
    for _ in range(steps):
        log_ratio = logits - REF_LOGITS          # log policy / reference, up to a constant that cancels
        surprise = 1 - sigmoid(beta * (log_ratio[win] - log_ratio[lose]))
        logits += rate * beta * (np.bincount(win, surprise, K) - np.bincount(lose, surprise, K)) / COMPARISONS
    return softmax(logits)


# --- compute ------------------------------------------------------------
win, lose = collect()
learned = fit_reward_model()
policy, dpo = best_policy(learned, BETA), train_dpo(DPO_STEPS, BETA)
betas = np.logspace(np.log10(5), np.log10(0.02), 80)
policies = np.array([best_policy(learned, b) for b in betas])
true_curve, proxy_curve = policies @ TRUE_REWARD, policies @ learned
kl = (policy * np.log(np.maximum(policy, 1e-300) / reference)).sum()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 9), height_ratios=[1, 1.2, 1.2], layout="constrained")
i = np.arange(K)
ax[0].hlines(TRUE_REWARD, i - 0.35, i + 0.35, color="k", lw=3, label="true quality")
ax[0].plot(i, learned, "C1o", label="learned from comparisons")
ax[0].axvspan(OVERRATED - 0.5, OVERRATED + 0.5, color="C1", alpha=0.12)
ax[0].set(title=f"rewards (shaded: the answer that labellers overrate by {LABELLER_BIAS})", ylabel="reward")
ax[0].legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.02))
ax[0].margins(y=0.2)
for shift, p, color, name in [(-0.26, reference, "0.7", "reference model"),
                              (0, policy, "C0", "RLHF: reference × exp(r / β)"),
                              (0.26, dpo, "C6", f"DPO after {DPO_STEPS} steps")]:
    ax[1].bar(i + shift, p, 0.25, color=color, label=name)
ax[1].set(title=f"policies at β = {BETA}", ylabel="probability")
ax[1].legend(loc="upper right")
for a in ax[:2]:
    a.set_xticks(i, [f"#{k + 1}" for k in i])
    a.set_xlim(-0.6, K - 0.4)

ax[2].semilogx(betas, proxy_curve, "C1", label="learned reward (what is optimized)")
ax[2].semilogx(betas, true_curve, "k", label="true reward")
ax[2].axvline(BETA, color="C0", ls="--", label="your β")
ax[2].set(title="reward hacking: what happens as the leash gets looser (smaller β, to the right)",
          xlabel="β", ylabel="mean reward of the policy", xlim=(5, 0.02))
ax[2].set_xticks([5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02], ["5", "2", "1", "0.5", "0.2", "0.1", "0.05", "0.02"])
ax[2].minorticks_off()
ax[2].legend(loc="upper left")

peak = true_curve.argmax()
print(f"reward model pair accuracy      {(learned[win] > learned[lose]).mean():.1%}")
print(f"KL(policy || reference)         {kl:.3f}")
print(f"true reward: reference {reference @ TRUE_REWARD:.3f}, "
      f"policy {policy @ TRUE_REWARD:.3f}, DPO {dpo @ TRUE_REWARD:.3f}")
print(f"highest true reward             {true_curve[peak]:.3f} at β = {betas[peak]:.2f}")
print(f"true reward at β = 0.02         {true_curve[-1]:.3f} (learned reward {proxy_curve[-1]:.3f})")
print(f"largest gap DPO vs closed form  {abs(policy - dpo).max():.4f}")
print(f"best answer                     #{TRUE_REWARD.argmax() + 1}")
plt.show()
