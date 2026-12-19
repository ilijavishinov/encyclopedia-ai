"""Speculative decoding: a small model guesses, the big model checks.

Runs the accept/reject rule on a toy vocabulary, shows that the emitted tokens follow
the big model exactly, and computes which draft length is fastest.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DRAFT_QUALITY = 0.6    # 1 = the draft model is identical to the target model
DRAFT_LENGTH = 4       # gamma: tokens guessed per target pass, 1 to 12
DRAFT_COST = 0.08      # c: cost of one draft pass, as a fraction of a target pass
TOKENS = 5000
SEED = 0

# next-token probabilities of the page: the big target model and a bad draft model
WORDS = ["the", "a", "cat", "dog", "sat", "ran", "on", "mat", "and", "."]
P = np.array([0.2088, 0.0465, 0.0095, 0.0228, 0.0887, 0.1756, 0.0141, 0.3600, 0.0674, 0.0065])
BAD = np.array([0.0470, 0.1006, 0.0069, 0.0967, 0.1018, 0.2472, 0.1404, 0.1146, 0.1137, 0.0311])
p = P / P.sum()
q = DRAFT_QUALITY * p + (1 - DRAFT_QUALITY) * BAD / BAD.sum()
rng = np.random.default_rng(SEED)


def speculate(gamma):
    """One target pass. Returns the emitted tokens and the number of accepted guesses."""
    emitted = []
    for token in rng.choice(len(p), gamma, p=q):                # the draft model guesses gamma tokens
        if rng.random() < min(1, p[token] / q[token]):         # accept if the target likes it enough
            emitted.append(token)
        else:                                                   # first rejection: fill the gap and stop
            missing = np.maximum(0, p - q)                      # where the draft model guesses too rarely
            return [*emitted, rng.choice(len(p), p=missing / missing.sum())], len(emitted)
    return [*emitted, rng.choice(len(p), p=p)], gamma           # everything accepted: one bonus token


def tokens_per_pass(alpha, gamma):
    """1 + alpha + alpha^2 + ... + alpha^gamma: guess i only counts if all guesses before it were right."""
    return sum(alpha**i for i in range(gamma + 1))


def speed_up(alpha, gamma, cost):
    return tokens_per_pass(alpha, gamma) / (gamma * cost + 1)


# --- compute ------------------------------------------------------------
alpha = np.minimum(p, q).sum()                                  # overlap of the two distributions
output, passes, accepted, checked = [], 0, 0, 0
while len(output) < TOKENS:
    tokens, good = speculate(DRAFT_LENGTH)
    output += tokens
    passes += 1
    accepted += good
    checked += min(good + 1, DRAFT_LENGTH)
frequency = np.bincount(output, minlength=len(p)) / len(output)
direct = np.bincount(rng.choice(len(p), len(output), p=p),
                     minlength=len(p)) / len(output)   # target model alone

lengths = np.arange(1, 13)
curve = [speed_up(alpha, g, DRAFT_COST) for g in lengths]
best = lengths[np.argmax(curve)]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
i = np.arange(len(p))
top.bar(i - 0.2, p, 0.36, color="C0", label="target model p")
top.bar(i + 0.2, q, 0.36, color="C2", label="draft model q")
top.plot(i - 0.2, frequency, "ko", ms=6, label=f"{len(output)} emitted tokens")
top.set(title="the output follows the target model, not the draft model", ylabel="probability")
top.set_xticks(i, WORDS)
top.legend()

bottom.plot(lengths, curve, "C0o-", label=f"your draft quality {DRAFT_QUALITY}")
for quality, color in [(0.2, "0.75"), (0.9, "0.5")]:
    a = np.minimum(p, quality * p + (1 - quality) * BAD / BAD.sum()).sum()
    bottom.plot(lengths, [speed_up(a, g, DRAFT_COST) for g in lengths], color=color, lw=1.4,
                label=f"draft quality {quality}")
bottom.plot(DRAFT_LENGTH, speed_up(alpha, DRAFT_LENGTH, DRAFT_COST), "C1o", ms=10, label="your draft length")
bottom.axhline(1, color="k", ls="--", lw=1, label="no speed-up")
bottom.set(title=f"speed-up in theory (draft cost {DRAFT_COST} of a target pass)", xlabel="draft length γ",
           ylabel="times faster",
           xticks=lengths, ylim=(0, None))
bottom.legend(loc="upper left")

print(f"acceptance rate        {alpha:.1%} in theory, {accepted / checked:.1%} simulated")
print(f"tokens per target pass {tokens_per_pass(alpha, DRAFT_LENGTH):.2f} in theory, "
      f"{len(output) / passes:.2f} simulated")
print(f"speed-up               {curve[DRAFT_LENGTH - 1]:.2f}x at γ = {DRAFT_LENGTH}, "
      f"best {max(curve):.2f}x at γ = {best}")
print(f"distance to target     {abs(frequency - p).sum() / 2:.3f} "
      f"(sampling the target directly: {abs(direct - p).sum() / 2:.3f})")
plt.show()
