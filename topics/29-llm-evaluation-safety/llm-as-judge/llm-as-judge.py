"""LLM-as-a-judge: scores for single answers or pairwise verdicts?

A toy judge grades answers of known quality. The script compares pointwise scores with
pairwise verdicts: how well they follow quality, agree with humans, and pick the better system.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

# --- knobs (same as on the page) ---------------------------------------
JUDGE_NOISE = 0.6   # how badly the judge reads an answer (sd, 0.1-1.5)
RUBRIC = False      # True: detailed rubric with anchored score levels
SCORE = "argmax"    # argmax: the judge's most likely digit; weighted: probability-weighted average (G-Eval)
GAP = 0.2           # true quality gap between the systems, B - A (0-0.5)
EVALUATIONS = 400   # simulated evaluations per point of the lower plot
SEED = 14

DIGITS = np.arange(1, 11)
# without a rubric the scores crowd together and the judge's scale drifts from call to call
center, slope, drift, width = (5.5, 1.7, 0.25, 0.6) if RUBRIC else (7.2, 0.9, 1.0, 0.7)
rng = np.random.default_rng(SEED)


def pointwise(quality):
    """One call per answer: the judge puts probabilities on the digits 1-10 and writes a score."""
    felt = quality + rng.normal(0, drift, quality.shape) + rng.normal(0, JUDGE_NOISE, quality.shape)
    logits = -((DIGITS - (center + slope * felt)[..., None]) ** 2) / (2 * width**2)
    if SCORE == "argmax":
        return DIGITS[logits.argmax(axis=-1)].astype(float)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (p / p.sum(axis=-1, keepdims=True)) @ DIGITS


def pairwise(a, b):
    """One call sees both answers, so the drift cancels. 1 = B is better, 0 = A, 0.5 = tie."""
    return verdict(b - a + rng.normal(0, JUDGE_NOISE * np.sqrt(2), a.shape), tie=0.1)


def human(a, b):
    return verdict(b - a + rng.normal(0, 0.5, a.shape), tie=0.25)


def verdict(difference, tie=0.0):
    return np.where(difference > tie, 1, np.where(difference < -tie, 0, 0.5))


def answers(shape, gap):
    """Quality of two systems' answers to the same prompts (some prompts are harder for both)."""
    prompt = rng.normal(size=shape)
    return prompt + rng.normal(0, 0.7, shape), prompt + gap + rng.normal(0, 0.7, shape)


def agreement(u, v):
    """Share of equal verdicts among the pairs where neither side called a tie."""
    clear = (u != 0.5) & (v != 0.5)
    return np.mean(u[clear] == v[clear])


# --- 1. does the score follow the true quality? -------------------------
quality = rng.normal(size=220)
scores = pointwise(quality)
rank_correlation = np.corrcoef(rankdata(quality), rankdata(scores))[0, 1]

# --- 2. validation: 600 pairs of equally good systems, judged by machines and two humans
a, b = answers(600, gap=0)
from_scores, from_pairs = verdict(pointwise(b) - pointwise(a)), pairwise(a, b)
human_1, human_2 = human(a, b), human(a, b)

# --- 3. how often does an evaluation with n prompts pick the better system? ---
prompts = [5, 10, 20, 50, 100, 200, 500]
right = {"pointwise": [], "pairwise": []}
for n in prompts:
    a, b = answers((EVALUATIONS, n), GAP)
    right["pointwise"].append(verdict((pointwise(b) - pointwise(a)).mean(axis=1)).mean())
    right["pairwise"].append(verdict(pairwise(a, b).mean(axis=1) - 0.5).mean())

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), layout="constrained")
jitter = rng.uniform(-0.22, 0.22, len(scores)) if SCORE == "argmax" else 0
top.scatter(quality, scores + jitter, s=16, alpha=0.7)
top.set(title=f"pointwise scores of 220 answers, {'with' if RUBRIC else 'without'} a rubric: "
        f"rank correlation {rank_correlation:.2f}",
        xlabel="true answer quality", ylabel="judge's score", ylim=(0.5, 10.5))
for (name, values), color in zip(right.items(), ["C1", "C2"]):
    bottom.semilogx(prompts, values, "o-", color=color, lw=2, label=name)
bottom.axhline(0.9, color="0.6", ls="--", label="90%")
bottom.set_xticks(prompts, prompts)
bottom.minorticks_off()
bottom.set(title=f"picking the better of two systems (true gap {GAP:g}, {EVALUATIONS} evaluations)",
           xlabel="prompts per evaluation", ylabel="right winner picked", ylim=(0.4, 1.02))
bottom.legend(loc="lower right")

at_100 = prompts.index(100)
print(f"rank correlation, judge score vs quality   {rank_correlation:.2f}")
print(f"pointwise pairs that end in a tie          {np.mean(from_scores == 0.5):.0%}")
print(f"agreement with a human: pairwise           {agreement(from_pairs, human_1):.0%}")
print(f"agreement with a human: pointwise          {agreement(from_scores, human_1):.0%}")
print(f"agreement of two humans                    {agreement(human_1, human_2):.0%}")
print(f"right winner with 100 prompts: pointwise   {right['pointwise'][at_100]:.0%}")
print(f"right winner with 100 prompts: pairwise    {right['pairwise'][at_100]:.0%}")
plt.show()
