"""Prompt engineering: every line of a prompt is evidence.

A toy reader starts with habits about what people usually want. Each piece of the prompt rules
readings out (Bayes' rule). Then a search tries all 416 possible prompts on a small test set.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PIECES = ["instruction", "format"]  # any of: role, instruction, format, rule, tags
EXAMPLES = 0          # number of examples in the prompt, 0 to 8
KIND = "mix"          # mix (varied, with tricky cases), easy (varied), same (all labelled bug)
TEST_CASES = 20       # messages used to choose the best prompt
SEARCHES = 40         # how often the search is repeated with new messages
SEED = 11

# Three questions the reader asks itself. The first option is what we want; the numbers are its habits.
QUESTIONS = {
    "which task?": (["label it", "judge the mood", "reply to it", "summarise it", "something else"],
                    [0.03, 0.12, 0.45, 0.20, 0.20]),
    "which form?": (["one word", "a sentence", "word + reasons"], [0.15, 0.55, 0.30]),
    "money AND fault?": (["billing", "bug"], [0.35, 0.65]),
}
# How well a piece fits each reading (1 = perfectly), and its length in tokens.
FIT = {
    "role": ([1, 1, 1.2, 1, 1], [1, 1, 1], [1, 1], 10),
    "instruction": ([1, 0.01, 0.005, 0.005, 0.02], [1, 0.7, 0.7], [1, 1], 12),
    "format": ([1, 1, 0.3, 0.3, 0.5], [1, 0.015, 0.015], [1, 1], 12),
    "rule": ([1, 0.3, 0.2, 0.2, 0.3], [1, 1, 1], [1, 0.04], 18),
    "tags": ([1] * 5, [1] * 3, [1] * 2, 8),
}
EXAMPLE_FIT = ([1, 0.1, 0.03, 0.05, 0.3], [1, 0.15, 0.15], [1, 1])
TRICKY_FIT = (*EXAMPLE_FIT[:2], [1, 0.15])   # only a tricky example teaches the money-first rule
# labels of the examples (0 billing, 1 bug, 2 other) and the positions of the tricky ones
SHOTS = {"mix": ([0, 1, 2, 0, 0, 1, 0, 2], {0, 3, 6}), "easy": ([0, 1, 2, 0, 1, 2, 0, 1], set()),
         "same": ([1] * 8, set())}

rng = np.random.default_rng(SEED)


def posterior(pieces, k, kind):
    """Habit times the fit of every piece, then normalise. One array per question."""
    fits = [FIT[p] for p in pieces] + [TRICKY_FIT if i in SHOTS[kind][1] else EXAMPLE_FIT for i in range(k)]
    out = []
    for q, (_, prior) in enumerate(QUESTIONS.values()):
        weight = np.prod([prior] + [f[q] for f in fits], axis=0)
        out.append(weight / weight.sum())
    return out


def new_messages(n):
    """Types: 0 money, 1 fault, 2 other, 3 money and fault. Scores are noisy hints for the three labels."""
    y = rng.choice(4, n, p=[0.3, 0.3, 0.2, 0.2])
    return y, rng.normal(size=(n, 3)) + 2.8 * (y[:, None] == np.arange(3)), rng.random((n, 4))


def label_ok(messages, k, kind):
    """The reader also learns from the examples how common each label is."""
    counts = 1 + np.bincount(SHOTS[kind][0][:k], minlength=3)
    return (messages[1] + np.log(counts / counts.sum())).argmax(1) == messages[0]


pool = new_messages(40_000)
simple = pool[0] < 3
accuracy = {(k, kind): label_ok(pool, k, kind)[simple].mean() for k in range(9) for kind in SHOTS}


def success(pieces, k, kind):
    """P(right task), P(right form), P(right content)."""
    task, form, rule = (p[0] for p in posterior(pieces, k, kind))
    leak = 0.01 if "tags" in pieces else 0.08   # the message itself is read as an instruction
    return task, form, (0.8 * accuracy[k, kind] + 0.2 * rule) * (1 - leak)


def length(pieces, k):
    return 16 + sum(FIT[p][3] for p in pieces) + 14 * k


# --- compute ------------------------------------------------------------
mine = success(PIECES, EXAMPLES, KIND)
total = np.prod(mine)
worth = {p: total - np.prod(success([q for q in PIECES if q != p], EXAMPLES, KIND)) for p in PIECES}
if EXAMPLES:
    worth[f"{EXAMPLES} examples"] = total - np.prod(success(PIECES, 0, KIND))

prompts = [([p for p, on in zip(FIT, switches) if on], k, kind)
           for switches in product([0, 1], repeat=5) for k in (0, 1, 2, 4, 8)
           for kind in (SHOTS if k else ["mix"])]
factors = np.array([success(*p) for p in prompts])
real = factors.prod(1)
sizes = np.array([length(p[0], p[1]) for p in prompts])

winners = []
for _ in range(SEARCHES):
    test = new_messages(TEST_CASES)
    y, _, u = test
    ok_for = {(k, kind): label_ok(test, k, kind) for k in (0, 1, 2, 4, 8) for kind in SHOTS}
    scores = []
    for (pieces, k, kind), (task, form, _) in zip(prompts, factors):
        rule = posterior(pieces, k, kind)[2][0]
        content = np.where(y == 3, u[:, 3] < rule, ok_for[k, kind])
        no_leak = u[:, 2] >= (0.01 if "tags" in pieces else 0.08)
        scores.append(np.mean((u[:, 0] < task) & (u[:, 1] < form) & no_leak & content))
    best = np.lexsort((sizes, -np.array(scores)))[0]   # best score, shortest prompt if tied
    winners.append((scores[best], real[best], sizes[best]))
winners = np.array(winners)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
readings = posterior(PIECES, EXAMPLES, KIND)
for ax, (name, (options, _)), p in zip(top.subplots(1, 3), QUESTIONS.items(), readings):
    ax.barh(options, p, color=["C0"] + ["C1"] * (len(p) - 1))
    ax.set(title=name, xlim=(0, 1), ylim=(4.6, -0.6))
left, right = bottom.subplots(1, 2, width_ratios=[1, 2])
left.bar(list(worth), [100 * w for w in worth.values()], color="C0")
left.set(title="what each line is worth", ylabel="points lost without it")
left.tick_params(axis="x", rotation=30)
right.scatter(sizes, real, s=9, color="0.6", label="all prompts: real rate")
right.scatter(winners[:, 2], winners[:, 0], s=28, color="C1", alpha=0.5,
              label=f"winners: score on {TEST_CASES} cases")
right.scatter(winners[:, 2], winners[:, 1], s=28, color="C2", alpha=0.5, label="winners: real rate")
right.scatter(length(PIECES, EXAMPLES), total, s=90, color="C0", edgecolor="k", label="your prompt")
right.set(title="searching for the best prompt", xlabel="prompt length (tokens)", ylabel="success rate",
          ylim=(0, 1.03))
right.legend(loc="lower right")

print(f"your prompt         {' + '.join(PIECES) or 'nothing'}, {EXAMPLES} examples ({KIND})")
print(f"task x form x content   {mine[0]:.1%} x {mine[1]:.1%} x {mine[2]:.1%} = {total:.1%}")
print(f"best possible       {real.max():.1%}")
print(f"winner's test score {winners[:, 0].mean():.1%}   (mean of {SEARCHES} searches on {TEST_CASES} cases)")
print(f"winner's real rate  {winners[:, 1].mean():.1%}")
plt.show()
