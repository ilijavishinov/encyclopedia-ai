"""Bayes' theorem: what a positive test really means.

Counts sick and healthy people among 1000 to show why most positive tests for a rare disease are
false alarms, and draws the answer for every possible prevalence.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PREVALENCE = 0.01    # P(sick) before any test, 0.001 to 0.5
SENSITIVITY = 0.90   # P(+ | sick), 0.5 to 1
SPECIFICITY = 0.95   # P(- | healthy), 0.5 to 0.999
SECOND_TEST = False  # True: the person already had one positive test, this is the second
PEOPLE = 1000


def bayes(prior, likelihood_if_true, likelihood_if_false):
    """P(H | E) = P(E | H) P(H) / P(E)."""
    joint_true = likelihood_if_true * prior
    joint_false = likelihood_if_false * (1 - prior)
    return joint_true / (joint_true + joint_false)


def after_positive(prior):
    return bayes(prior, SENSITIVITY, 1 - SPECIFICITY)


def nearest(x):                      # ordinary rounding (Python's round() sends 0.5 to the even number)
    return int(x + 0.5)


# --- compute ------------------------------------------------------------
# yesterday's posterior is today's prior
prior = after_positive(PREVALENCE) if SECOND_TEST else PREVALENCE
posterior = after_positive(prior)
if_negative = bayes(prior, 1 - SENSITIVITY, SPECIFICITY)

# the same calculation with whole people ("natural frequencies")
sick = nearest(PEOPLE * prior)
true_pos = nearest(sick * SENSITIVITY)
false_pos = nearest((PEOPLE - sick) * (1 - SPECIFICITY))
groups = [                           # (label, number of people, style of the dot)
    ("sick & positive", true_pos, dict(color="C1")),
    ("sick & missed", sick - true_pos, dict(facecolor="none", edgecolor="C1", lw=1.6)),
    ("healthy & false positive", false_pos, dict(color="C0")),
    ("healthy & negative", PEOPLE - sick - false_pos, dict(color="0.85")),
]

# odds form: the likelihood ratio multiplies the odds
likelihood_ratio = SENSITIVITY / (1 - SPECIFICITY)
odds = prior / (1 - prior) * likelihood_ratio

# --- draw ---------------------------------------------------------------
fig, (people, curve) = plt.subplots(2, 1, figsize=(8, 7.6), height_ratios=[1.5, 1], layout="constrained")
first = 0
for label, count, style in groups:
    i = np.arange(first, first + count)
    people.scatter(i % 40, -(i // 40), s=42, label=f"{label} ({count})", **style)
    first += count
people.set(xticks=[], yticks=[], title=f"{PEOPLE} people with prior P(sick) = {prior:.1%}: "
           f"{true_pos} of {true_pos + false_pos} positives are sick")
people.grid(False)
people.spines[:].set_visible(False)
people.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4, columnspacing=1.2, handletextpad=0.2)

p = np.geomspace(0.001, 0.5, 300)
curve.plot(p, after_positive(p), color="C1", lw=2.5, label="after one positive test")
curve.plot(p, after_positive(after_positive(p)), "--", color="C1", label="after two positive tests")
curve.plot(p, p, ":", color="0.5", label="before any test")
curve.plot(PREVALENCE, posterior, "o", color="C1", mec="k", ms=9)
curve.annotate(f"{posterior:.1%}", (PREVALENCE, posterior), xytext=(9, -11), textcoords="offset points")
curve.set(xscale="log", xlabel="prevalence (log scale)", ylabel="P(sick | positive)", ylim=(0, 1.04))
curve.set_xticks([0.001, 0.01, 0.1, 0.5], ["0.1%", "1%", "10%", "50%"])
curve.legend(loc="upper left")

print(f"prior used           {prior:.2%}")
print(f"P(sick | +)          {posterior:.1%}")
print(f"count view           {true_pos} / {true_pos + false_pos}")
print(f"likelihood ratio +   {likelihood_ratio:.1f}")
print(f"posterior odds       {odds:.3f}  ->  probability {odds / (1 + odds):.1%} (the same answer)")
print(f"P(sick | -)          {if_negative:.2%}")
plt.show()
