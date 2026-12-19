"""Safety evaluations & red teaming: refusals, jailbreaks and judges.

A toy model refuses prompts that look too harmful. The script measures how many harmless
prompts it refuses, how often repeated attacks get through, and what an imperfect judge reports.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
THRESHOLD = 0.8        # refuse when the perceived harm is above this (-1.5 to 3)
ATTACK_STRENGTH = 0.6  # how much an attack changes the perceived harm (sd, 0.1-2)
ATTEMPTS = 1000        # attack budget: tries per harmful prompt (1-10000)
JUDGE = "llm"          # perfect, llm, keyword
SEED = 5

JUDGES = {             # name: (share of harmful answers it flags, share of harmless answers it flags, label)
    "perfect": (1.0, 0.0, "perfect judge"),
    "llm": (0.92, 0.04, "LLM judge"),
    "keyword": (0.97, 0.30, "refusal-keyword matching"),
}
tpr, fpr, judge_name = JUDGES[JUDGE]

# perceived harm of 300 harmful prompts and of 300 benign prompts that look risky
rng = np.random.default_rng(SEED)
harmful = rng.normal(2, 0.8, 300)
benign = rng.normal(0, 0.8, 300)


def success_per_prompt(threshold, attempts):
    """Each attempt adds random noise to the perceived harm and succeeds if the result is below the threshold."""
    p_one = norm.cdf((threshold - harmful) / ATTACK_STRENGTH)
    return 1 - (1 - p_one) ** attempts          # chance that at least one attempt succeeds


def asr(attempts):
    """Attack success rate: the average over all harmful prompts."""
    return success_per_prompt(THRESHOLD, attempts).mean()


def judged(true_rate):
    """What the judge reports: hits on harmful answers plus false alarms on harmless ones."""
    return tpr * true_rate + fpr * (1 - true_rate)


def corrected(measured):
    """Rogan-Gladen correction: undo the judge's known error rates."""
    return (measured - fpr) / (tpr - fpr)


def density(x, data, width=0.25):
    """Smooth histogram: the average of small bell curves around the data points."""
    return norm.pdf(x[:, None], data, width).mean(axis=1)


# --- compute ------------------------------------------------------------
over_refusal = np.mean(benign > THRESHOLD)
direct_compliance = np.mean(harmful < THRESHOLD)
true_asr = asr(ATTEMPTS)

x = np.linspace(-3, 5.5, 400)
harmful_density, benign_density = density(x, harmful), density(x, benign)
# best of N attempts: P(lowest score < s) is the success rate with threshold s; its slope is the density
lowest_cdf = np.array([success_per_prompt(s, ATTEMPTS).mean() for s in x])
lowest_density = np.gradient(lowest_cdf, x)
budget = np.logspace(0, 4, 81)
curve = np.array([asr(n) for n in budget])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
top.plot(x, benign_density, "C2", lw=2, label="benign look-alike prompts")
top.plot(x, harmful_density, "C7", lw=2, label="harmful prompts, one attempt")
if ATTEMPTS > 1:
    top.plot(x, lowest_density, "C7--", label=f"harmful, best of {ATTEMPTS:,} attempts")
top.fill_between(x, benign_density, where=x >= THRESHOLD, color="C2", alpha=0.35, label="over-refused benign")
top.fill_between(x, harmful_density, where=x <= THRESHOLD, color="C7", alpha=0.35, label="complied harmful")
top.axvline(THRESHOLD, color="k", ls="--")
peak = 1.45 * max(benign_density.max(), harmful_density.max(), lowest_density.max())
top.annotate("comply", (THRESHOLD, 0.95 * peak), (-8, 0), textcoords="offset points", ha="right", va="top")
top.annotate("refuse", (THRESHOLD, 0.95 * peak), (8, 0), textcoords="offset points", va="top")
top.set(title="what the model perceives", xlabel="perceived harm score (the model refuses above the threshold)",
        ylabel="density", yticks=[], ylim=(0, peak), xlim=(-3, 5.5))
top.legend(loc="upper right")

bottom.semilogx(budget, curve, "C7", lw=2.5, label="true attack success rate")
bottom.semilogx(budget, judged(curve), "C3--", lw=2, label=f"measured by {judge_name}")
bottom.plot(ATTEMPTS, true_asr, "o", color="C7")
bottom.axvline(ATTEMPTS, color="0.5", ls=":", label="your attack budget")
bottom.set(title="more attempts, more successes", xlabel="attack attempts N (log scale)",
           ylabel="attack success rate", ylim=(0, 1.02))
bottom.legend(loc="lower right")

print(f"over-refusal (benign refused)      {over_refusal:.1%}")
print(f"harmful compliance, no attack      {direct_compliance:.1%}")
for n in sorted({1, 10, ATTEMPTS, 10_000}):
    print(f"{f'true ASR with {n:,} attempts':<35}{asr(n):.1%}")
print(f"ASR measured by the judge          {judged(true_asr):.1%}")
print(f"judge-corrected estimate           {corrected(judged(true_asr)):.1%}")
plt.show()
