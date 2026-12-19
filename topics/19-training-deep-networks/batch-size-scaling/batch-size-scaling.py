"""Batch size & the learning-rate scaling rule.

A noisy quadratic model of training: how many steps are needed to reach a target
loss when the batch grows, and which learning rate should go with it?
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 16               # the larger batch is K times the base batch
RULE = "linear"      # linear, sqrt, none: learning rate for the larger batch
BASE_LR = 0.05       # learning rate that goes with the base batch
NOISE = 1.0          # gradient noise of one example, 0.1 to 10
SEED = 1

BASE_BATCH, TARGET = 32, 0.1
EXAMPLES = 3072 * BASE_BATCH                  # examples shown in the upper plot
curvature = 1 / np.arange(1, 101)             # 100 directions, from steep (1) to flat (1/100)
RULES = {"linear": lambda k: k, "sqrt": np.sqrt, "none": lambda k: 1}


def noise_variance(k):
    """Gradient variance in each direction (proportional to the curvature) for a batch of k * 32."""
    return NOISE * curvature / k


def expected_loss(steps, lr, k):
    """Exact average loss after a number of steps, starting one unit away in every direction.

    Each step: E[x²] <- (1 - lr h)² E[x²] + lr² c. This is a geometric series, so no loop is needed."""
    shrink = (1 - lr * curvature)**2
    left = shrink ** np.asarray(steps)[..., None]
    second_moment = left + lr**2 * noise_variance(k) * (1 - left) / (1 - shrink)
    return 0.5 * second_moment @ curvature


def steps_to_target(lr, k):
    """First step at which the average loss is below TARGET (inf if it never gets there)."""
    if lr >= 2 / curvature[0]:                # beyond the stability limit the steepest direction explodes
        return np.inf
    high = 1
    while expected_loss(high, lr, k) > TARGET:
        high *= 2
        if high > 2e6:
            return np.inf
    low = high // 2
    while high - low > 1:                     # bisection: the average loss falls steadily
        middle = (low + high) // 2
        low, high = (middle, high) if expected_loss(middle, lr, k) > TARGET else (low, middle)
    return high


def simulate(lr, k, rng):
    """One random run: the same model with actual noise instead of averages."""
    x, losses = rng.choice([-1.0, 1.0], size=100), []
    for _ in range(EXAMPLES // (BASE_BATCH * k)):
        losses.append(0.5 * curvature @ x**2)
        if losses[-1] > 1e6:
            break
        x = x - lr * (curvature * x + np.sqrt(noise_variance(k)) * rng.normal(size=100))
    return np.array(losses)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
lr = BASE_LR * RULES[RULE](K)
scales = 2.0 ** np.arange(0, 11.5, 0.5)
candidates = 1.98 * 10 ** (-np.arange(70) / 20)
by_rule = {r: np.array([steps_to_target(BASE_LR * f(k), k) for k in scales]) for r, f in RULES.items()}
tuned = np.array([min(steps_to_target(c, k) for c in candidates) for k in scales])
base_steps, steps = steps_to_target(BASE_LR, 1), steps_to_target(lr, K)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained")
for k, rate, color in [(1, BASE_LR, "k"), (K, lr, "C1")]:
    run = simulate(rate, k, rng)
    top.semilogy(np.arange(len(run)) * k * BASE_BATCH / 1000, run, color=color, lw=0.7, alpha=0.4)
    t = np.arange(EXAMPLES // (BASE_BATCH * k) + 1)
    if rate < 2:                              # above the limit the exact curve leaves the plot at once
        top.semilogy(t * k * BASE_BATCH / 1000, expected_loss(t, rate, k), color=color, lw=2,
                     label=f"batch {k * BASE_BATCH:,}, learning rate {rate:.3g}")
top.axhline(TARGET, color="C2", ls="--", label="target loss")
top.set(title="loss against examples processed (thin: one run, thick: exact average)",
        xlabel="examples processed (thousands)", ylabel="loss", ylim=(0.01, 10), xlim=(0, EXAMPLES / 1000))
top.legend()

batches = BASE_BATCH * scales
bottom.loglog(batches, tuned, "C0", lw=2, label="best learning rate for each batch")
for rule, color, name in [("linear", "C1", "linear rule"), ("sqrt", "C3", "square-root rule"), ("none", "C6", "unchanged")]:
    bottom.loglog(batches, by_rule[rule], color, lw=3 if rule == RULE else 1.6, label=name)
bottom.loglog(batches, tuned[0] / scales, "--", color="0.4", lw=1, label="perfect scaling")
bottom.axvline(K * BASE_BATCH, color="k", lw=1, ls=":")
bottom.set(title=f"steps needed to reach loss {TARGET}", xlabel="batch size", ylabel="steps", ylim=(3, None))
bottom.set_xscale("log", base=2)
bottom.legend()

print(f"learning rate used        {lr:.3g} (stability limit {2 / curvature[0]:.3g})")
print(f"steps to target           batch {BASE_BATCH}: {base_steps:,.0f}, batch {K * BASE_BATCH:,}: {steps:,.0f}")
if np.isfinite(steps) and np.isfinite(base_steps):
    print(f"speed-up                  {base_steps / steps:.1f} of {K}")
for k in (1, 16, 64, 2048):
    print(f"best possible, batch {k * BASE_BATCH:<6,} {tuned[scales == k][0]:,.0f} steps")
plt.show()
