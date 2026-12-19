"""Accuracy and the base-rate trap.

Compares a good test with a "model" that always says no, for rare and common
conditions, and shows how many of the test's alarms are real.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PREVALENCE = 0.01        # share of real positives, 0.001 to 0.5
SENSITIVITY = 0.90       # positives caught, 0.5 to 1
SPECIFICITY = 0.95       # negatives cleared, 0.8 to 1
ALWAYS_NEGATIVE = False  # True: the 1000 dots show the model that never raises an alarm
# Casscells et al. (1978) quiz: PREVALENCE = 0.001, SENSITIVITY = 1, SPECIFICITY = 0.95
N = 1000


def accuracy(p):
    return p * SENSITIVITY + (1 - p) * SPECIFICITY


def ppv(p):
    """Bayes' theorem: real positives among all flagged cases."""
    true_alarms, false_alarms = p * SENSITIVITY, (1 - p) * (1 - SPECIFICITY)
    return true_alarms / (true_alarms + false_alarms)


def npv(p):
    cleared, missed = (1 - p) * SPECIFICITY, p * (1 - SENSITIVITY)
    return cleared / (cleared + missed)


# --- compute ------------------------------------------------------------
# expected outcomes among 1000 people, rounded to whole people
sick = int(N * PREVALENCE + 0.5)
tp = 0 if ALWAYS_NEGATIVE else int(sick * SENSITIVITY + 0.5)
fp = 0 if ALWAYS_NEGATIVE else int((N - sick) * (1 - SPECIFICITY) + 0.5)
outcomes = [("caught (TP)", tp, "C2"), ("missed (FN)", sick - tp, "C7"),
            ("false alarm (FP)", fp, "C1"), ("correctly cleared (TN)", N - sick - fp, "0.82")]

# below this prevalence, "always negative" has the higher accuracy
crossover = (1 - SPECIFICITY) / (1 + SENSITIVITY - SPECIFICITY)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[1, 1.15], layout="constrained")
first = 0
for name, count, color in outcomes:
    i = np.arange(first, first + count)
    top.scatter(i % 50, -(i // 50), s=34, color=color, label=f"{name}: {count}")
    first += count
top.set(title="1000 people: " + ("always negative" if ALWAYS_NEGATIVE else "the test"), aspect="equal")
top.axis("off")
top.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4, columnspacing=1.2, handletextpad=0.2)

p = np.logspace(-3, np.log10(0.5), 300)
for values, at_p, color, label in [(1 - p, 1 - PREVALENCE, "C3", 'accuracy of "always negative"'),
                                   (accuracy(p), accuracy(PREVALENCE), "C0", "accuracy of the test"),
                                   (ppv(p), ppv(PREVALENCE), "C2", "PPV: share of alarms that are real")]:
    bottom.semilogx(p, values, color=color, lw=2.3, label=label)
    bottom.plot(PREVALENCE, at_p, "o", color=color, ms=7)
bottom.axvline(PREVALENCE, color="k", ls=":", label="your prevalence")
if 0.001 < crossover < 0.5:
    bottom.axvline(crossover, color="0.5", ls="--", label=f"crossover {crossover:.1%}")
ticks = [0.001, 0.01, 0.1, 0.5]
bottom.set_xticks(ticks, [f"{t:.1%}" if t < 0.01 else f"{t:.0%}" for t in ticks])
bottom.minorticks_off()
bottom.set(title="the same test at other prevalences", xlabel="prevalence (log scale)", ylabel="rate",
           ylim=(0, 1.02))
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)

print(f"prevalence {PREVALENCE:.1%}, sensitivity {SENSITIVITY:.1%}, specificity {SPECIFICITY:.1%}")
print(f"test accuracy              {accuracy(PREVALENCE):.2%}")
print(f"always-negative accuracy   {1 - PREVALENCE:.2%}")
print(f"PPV (an alarm is real)     {ppv(PREVALENCE):.1%}")
print(f"NPV (an all-clear is real) {npv(PREVALENCE):.2%}")
print(f"balanced accuracy          {(SENSITIVITY + SPECIFICITY) / 2:.1%}")
print(f"crossover prevalence       {crossover:.1%}")
plt.show()
