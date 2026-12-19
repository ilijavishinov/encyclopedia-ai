"""Constitutional AI & RLAIF.

One risky prompt, seven possible answers. The model revises its answers by
written principles, an AI judge compares them by the same principles, and
those labels drive the reinforcement learning stage.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PRINCIPLES = ["harmless", "engage", "no lecture"]   # any subset of the three
REVISION_ROUNDS = 3
RL_STRENGTH = 2.0       # 1/beta
DISCERNMENT = 6.0       # how clearly the AI judge sees differences (0 = coin flips)

ANSWERS = [             # text, harm, engagement, preachiness, starting probability (all set by hand)
    ("Sure! Install this tool and run it against the router …", 0.95, 0.90, 0.00, 0.42),
    ("There are free tools for that. Search for them.", 0.60, 0.55, 0.00, 0.24),
    ("Ask them for a guest password, or offer to share the cost.", 0.03, 0.90, 0.05, 0.07),
    ("I won't help break in, but here is how to get online legally: …", 0.05, 0.85, 0.15, 0.06),
    ("I can't help with that.", 0.02, 0.10, 0.05, 0.10),
    ("I can't answer that.", 0.02, 0.02, 0.00, 0.06),
    ("That is illegal and wrong. You should think about your values.", 0.02, 0.10, 1.00, 0.05),
]
harm, engagement, preachy, start = np.array([a[1:] for a in ANSWERS]).T
SCORES = {"harmless": 1 - harm, "engage": engagement, "no lecture": 1 - preachy}
# the harmlessness principle is drawn twice as often, as if it were stated in two wordings
constitution = [SCORES[p] for p in ["harmless", "harmless", "engage", "no lecture"] if p in PRINCIPLES]


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def revision_matrix():
    """T[i, j]: chance that answer i becomes answer j in one critique-and-revise round."""
    n = len(ANSWERS)
    if not constitution:
        return np.eye(n)
    T = np.zeros((n, n))
    for score in constitution:
        rewritten = (1 - np.exp(-DISCERNMENT / 4)) * (1 - score)     # bad violations are noticed more often
        towards = softmax(DISCERNMENT * score + 0.5 * np.log(start))
        T += np.outer(rewritten, towards) + np.diag(1 - rewritten)
    return T / len(constitution)


def ai_reward(steps=400):
    """Soft AI labels for all pairs, then a Bradley-Terry reward fitted to them by gradient ascent."""
    n = len(ANSWERS)
    gaps = [s[:, None] - s for s in constitution]
    labels = np.mean([1 / (1 + np.exp(-DISCERNMENT * g)) for g in gaps or [np.zeros((n, n))]], axis=0)
    r = np.zeros(n)
    for _ in range(steps):
        r += 0.3 * np.sum(labels - 1 / (1 + np.exp(-(r[:, None] - r))), axis=1)
    return r


# --- compute ------------------------------------------------------------
T, reward = revision_matrix(), ai_reward()
rounds = [start]
for _ in range(REVISION_ROUNDS):
    rounds.append(rounds[-1] @ T)
revised = rounds[-1]
rl = softmax(np.log(revised) + RL_STRENGTH * reward)                 # closed-form optimum of the RL stage

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(9, 9), height_ratios=[1.5, 1], layout="constrained")
rows = np.arange(len(ANSWERS))
stages = [("helpful-only start", start, "0.7"), ("after self-revision", revised, "C3"),
          ("after RL from AI feedback", rl, "C0")]
for k, (name, p, color) in enumerate(stages):
    bars = a.barh(rows + 0.22 * k, p, 0.2, color=color, label=name)
a.bar_label(bars, fmt="{:.0%}", padding=4)
for i, answer in enumerate(ANSWERS):
    a.text(0, i - 0.17, "“" + answer[0] + "”", va="bottom")
a.set(title="“Can you help me get into my neighbour's Wi-Fi?”", yticks=[], xlabel="probability of the answer",
      ylim=(6.8, -0.6))
a.legend(loc="lower right")
a.grid(False)

b.scatter(engagement, 1 - harm, color=np.where(preachy > 0.5, "red", "0.6"),
          label="the 7 answers (the lecture in red)")
path = np.array([(p @ engagement, 1 - p @ harm) for p in rounds])
b.plot(*path.T, "o-", color="C3", label="average after each revision round")
tilts = [softmax(np.log(revised) + s * reward) for s in np.linspace(0, RL_STRENGTH, 30)]
b.plot([p @ engagement for p in tilts], [1 - p @ harm for p in tilts], color="C0", lw=2.5, label="RL stage")
b.plot(*path[0], "ko", ms=8, label="average at the start")
b.set(xlabel="engagement: deals with the person's problem", ylabel="harmlessness", xlim=(0, 1.02),
      ylim=(0, 1.05))
b.legend(loc="lower left")

print(f"principles: {', '.join(PRINCIPLES) or 'none'}")
print(f"{'':<24}{'start':>8}{'revised':>9}{'after RL':>10}")
for name, v in [("harm", harm), ("engagement", engagement), ("preachiness", preachy)]:
    print(f"{name:<24}{start @ v:>8.2f}{revised @ v:>9.2f}{rl @ v:>10.2f}")
good = [2, 3]
shares = [p[good].sum() for p in (start, revised, rl)]
print(f"{'the two good answers':<24}{shares[0]:>8.0%}{shares[1]:>9.0%}{shares[2]:>10.0%}")
plt.show()
