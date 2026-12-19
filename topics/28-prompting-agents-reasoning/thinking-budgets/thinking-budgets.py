"""Thinking budgets: when should a model stop thinking?

Every block of thinking adds a noisy hint to the evidence. Compare three rules: the same length for all
questions, stopping when the evidence is clear, and budget forcing (a cut-off and the word "Wait").
"""
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
THRESHOLD = 2.0     # the model stops when its evidence reaches this value
WAITS = 0           # how often "Wait" is added when it wants to stop
MAX_TOKENS = 16000  # budget: the thinking is cut off here
TRICK_SHARE = 0.1   # share of questions on which thinking leads astray
QUESTIONS = 1800
SEED = 1

BLOCK, LONGEST = 250, 64                # tokens per block of thinking, most blocks
WAIT_BLOCKS = 4                         # one "Wait" = at least 1,000 more tokens
DRIFT = {"easy": 0.9, "medium": 0.4, "hard": 0.16, "trick": -0.25}  # strength of one hint

rng = np.random.default_rng(SEED)
names = list(DRIFT)
is_trick = np.arange(QUESTIONS) < round(TRICK_SHARE * QUESTIONS)
kind = np.where(is_trick, 3, np.arange(QUESTIONS) % 3)
hints = np.array(list(DRIFT.values()))[kind, None] + rng.normal(size=(QUESTIONS, LONGEST))
evidence = hints.cumsum(1)              # positive: leans towards the right answer


def think(threshold, waits=0, max_blocks=LONGEST):
    """Blocks of thinking and correctness of every question under budget forcing."""
    blocks = np.zeros(QUESTIONS, int)
    for q in range(QUESTIONS):
        sure = np.abs(evidence[q]) >= threshold
        t, left = 0, waits
        while t < max_blocks:
            t += 1
            if sure[t - 1]:
                if left == 0:
                    break
                left -= 1
                t = min(t + WAIT_BLOCKS - 1, max_blocks)   # suppress the stop, keep thinking
        blocks[q] = t
    return blocks, evidence[np.arange(QUESTIONS), blocks - 1] > 0


def same_length(t):
    """Exact accuracy if every question gets t blocks: the evidence is Normal(drift * t, t)."""
    phi = NormalDist().cdf
    ordinary = np.mean([phi(DRIFT[k] * np.sqrt(t)) for k in names[:3]])
    return TRICK_SHARE * phi(DRIFT["trick"] * np.sqrt(t)) + (1 - TRICK_SHARE) * ordinary


# --- compute ------------------------------------------------------------
blocks, right = think(THRESHOLD, WAITS, MAX_TOKENS // BLOCK)
thresholds = [0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 14]
own = np.array([(b.mean(), r.mean()) for b, r in map(think, thresholds)])
lengths = np.geomspace(1, LONGEST, 60)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["walks", "walks"], ["cost", "kinds"]], figsize=(9, 7), layout="constrained")
for q in rng.choice(QUESTIONS, 18, replace=False):
    path = np.r_[0, evidence[q, :blocks[q]]]
    color = "C2" if right[q] else "C7"
    ax["walks"].plot(np.arange(len(path)) * BLOCK, path, color=color, alpha=0.8, lw=1.3)
    ax["walks"].plot((len(path) - 1) * BLOCK, path[-1], "o", ms=5, color=color)
ax["walks"].plot([], [], color="C2", label="answer right")
ax["walks"].plot([], [], color="C7", label="answer wrong")
for a in (-THRESHOLD, THRESHOLD):
    ax["walks"].axhline(a, color="0.4", ls="--")
ax["walks"].set(title="evidence while thinking (dashed: sure enough to stop)", xlabel="tokens of thinking")
ax["walks"].legend()

ax["cost"].semilogx(lengths * BLOCK, [same_length(t) for t in lengths], "--", color="0.4",
                    label="same length for all")
ax["cost"].plot(own[:, 0] * BLOCK, own[:, 1], color="C0", label="the model decides")
ax["cost"].plot(blocks.mean() * BLOCK, right.mean(), "o", ms=9, color="C1", mec="k", label="this setting")
ax["cost"].set(title="accuracy against price", xlabel="tokens per question", ylabel="right answers")
ax["cost"].legend()

present = [k for k in range(4) if (kind == k).any()]
accuracy = [right[kind == k].mean() for k in present]
labels = [f"{names[k]}\n{blocks[kind == k].mean() * BLOCK:,.0f} tokens" for k in present]
bars = ax["kinds"].bar(labels, accuracy, color=[["C2", "C0", "C6", "C7"][k] for k in present])
ax["kinds"].bar_label(bars, [f"{a:.0%}" for a in accuracy])
ax["kinds"].set(title="by kind of question", ylim=(0, 1.1))

print(f"threshold {THRESHOLD}, {WAITS} x Wait, at most {MAX_TOKENS:,} tokens")
print(f"right answers                   {right.mean():.1%}")
print(f"tokens per question             {blocks.mean() * BLOCK:,.0f}")
print(f"same length for all, same cost  {same_length(blocks.mean()):.1%}")
for k in present:
    q = kind == k
    print(f"  {names[k]:<8}{right[q].mean():>6.0%} right, {blocks[q].mean() * BLOCK:>7,.0f} tokens")
plt.show()
