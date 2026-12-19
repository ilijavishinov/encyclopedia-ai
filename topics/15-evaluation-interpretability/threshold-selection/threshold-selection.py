"""Threshold selection: from a requirement to an operating point.

Picks a decision threshold on a small validation set with four rules and compares them on the
ROC curve and as cost lines. Then repeats the recall rule on fresh validation sets: how often
is the promised recall really reached on new data?
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, norm

# --- knobs (same as on the page) ---------------------------------------
SEPARATION = 1.5       # distance d between the class means (AUC = Phi(d / sqrt 2))
VALIDATION_SIZE = 200
RECALL_TARGET = 0.9
CONSERVATIVE = False   # True: the Wilson lower bound of the recall must reach the target
PREVALENCE = 0.3       # share of positives in the validation set
REPEATS = 400
SEED = 6
Z = 1.645              # one-sided 95 % normal quantile

# the true model: negatives score N(0, 1), positives N(d, 1)
def true_tpr(t): return norm.sf(t - SEPARATION)
def true_fpr(t): return norm.sf(t)


def wilson_lower_bound(recall, m):
    centre = recall + Z**2 / (2 * m)
    half_width = Z * np.sqrt(recall * (1 - recall) / m + Z**2 / (4 * m**2))
    return (centre - half_width) / (1 + Z**2 / m)


def validation_roc(rng):
    """Score a validation set; going down the ranking, count the positives and negatives above each score."""
    m = round(VALIDATION_SIZE * PREVALENCE)
    y = np.arange(VALIDATION_SIZE) < m
    score = rng.normal(size=VALIDATION_SIZE) + SEPARATION * y
    order = np.argsort(-score)
    return score[order], np.cumsum(y[order]), np.cumsum(~y[order])


def choose_thresholds(score, tp, fp):
    """Every validation score is a candidate threshold; each rule picks one."""
    m, n_neg = tp[-1], fp[-1]
    tpr, fpr = tp / m, fp / n_neg
    f1 = 2 * tp / (2 * tp + fp + (m - tp))
    recall = wilson_lower_bound(tpr, m) if CONSERVATIVE else tpr
    meets_target = recall >= RECALL_TARGET
    strictest = np.argmax(meets_target) if meets_target.any() else len(score) - 1   # first True
    return {"Youden's J": score[np.argmax(tpr - fpr)],
            "closest to (0,1)": score[np.argmin(fpr**2 + (1 - tpr) ** 2)],
            "max F1": score[np.argmax(f1)],
            "recall ≥ target": score[strictest]}


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
score, tp, fp = validation_roc(rng)
chosen = choose_thresholds(score, tp, fp)
repeats = np.array([choose_thresholds(*validation_roc(rng))["recall ≥ target"] for _ in range(REPEATS)])
achieved = true_tpr(repeats)
missed = achieved < RECALL_TARGET

# the same without simulation: the rule puts the threshold at the k-th best of the m validation positives,
# and the true recall there follows a Beta(k, m + 1 - k) distribution
m = tp[-1]
counts = np.arange(1, m + 1)
passes = (wilson_lower_bound(counts / m, m) if CONSERVATIVE else counts / m) >= RECALL_TARGET
possible = passes.any()       # a small validation set cannot prove a very high recall
exact = beta(counts[passes][0], m + 1 - counts[passes][0]) if possible else None

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["roc", "cost"], ["repeats", "repeats"]], figsize=(9, 8),
                             height_ratios=[1.35, 1], layout="constrained")
t = np.linspace(-4, 6, 400)
colors = dict(zip(chosen, ["C1", "C6", "C4", "C2"]))
ax["roc"].plot([0, 1], [0, 1], ":", color="0.6")
ax["roc"].step(np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]], where="post", color="0.45", lw=1.2, label="validation ROC")
ax["roc"].plot(true_fpr(t), true_tpr(t), "C0", lw=2.2, label="true ROC")
ax["roc"].axhline(RECALL_TARGET, color="C2", ls="--", lw=1)
for (name, threshold), size in zip(chosen.items(), [11, 9, 6, 8]):
    ax["roc"].plot(true_fpr(threshold), true_tpr(threshold), "o", ms=size, color=colors[name], label=name)
ax["roc"].set(title="operating points (true rates)", xlabel="false positive rate", ylabel="true positive rate")
ax["roc"].legend(loc="lower right")

# a threshold is a straight line from (0, FPR) to (1, FNR); the envelope is the cheapest line at each x
x = np.linspace(0, 1, 201)
lines = np.outer(1 - true_tpr(t), x) + np.outer(true_fpr(t), 1 - x)
ax["cost"].plot(x, np.minimum(x, 1 - x), "--", color="0.6", label="no model: all negative / all positive")
ax["cost"].plot(x, lines.min(0), color="0.3", lw=3.5, label="best achievable cost (envelope)")
for name, threshold in chosen.items():
    ax["cost"].plot([0, 1], [true_fpr(threshold), 1 - true_tpr(threshold)], color=colors[name])
ax["cost"].set(title="cost curves: one line per threshold", xlabel="PC(+), probability cost of the positive class",
               ylabel="normalised expected cost", xlim=(0, 1), ylim=(0, 0.72))
ax["cost"].legend(loc="upper center")

bins = np.linspace(max(0.5, RECALL_TARGET - 0.2), min(1, RECALL_TARGET + 0.1), 31)
for group, color, label in [(~missed, "C2", "met the target"), (missed, "C7", "missed the target")]:
    ax["repeats"].hist(achieved[group], bins, color=color, rwidth=0.9, label=f"{label} ({group.mean():.0%})")
ax["repeats"].axvline(RECALL_TARGET, color="k", ls="--", label="target r")
ax["repeats"].set(title=f"recall rule repeated on {REPEATS} validation sets",
                  xlabel="true recall achieved on new data", ylabel="repeats")
ax["repeats"].legend(loc="upper left")

print(f"validation set: {VALIDATION_SIZE} cases, {tp[-1]} positives; AUC {norm.cdf(SEPARATION / np.sqrt(2)):.2f}")
print(f"{'rule':<18}{'threshold':>9}{'TPR':>7}{'FPR':>7}   cheapest at PC(+)")
for name, threshold in chosen.items():
    touch = norm.pdf(threshold) / (norm.pdf(threshold) + norm.pdf(threshold - SEPARATION))
    print(f"{name:<18}{threshold:>9.2f}{true_tpr(threshold):>7.0%}{true_fpr(threshold):>7.0%}{touch:>12.2f}")
print(f"\nrecall rule, {REPEATS} repeats{' (conservative)' if CONSERVATIVE else ''}")
print(f"missed the target  {missed.mean():.1%}")
print(f"mean true recall   {achieved.mean():.3f}   (worst {achieved.min():.0%})")
print(f"SD of the recall   {achieved.std():.3f}")
print(f"mean true FPR      {true_fpr(repeats).mean():.3f}")
if possible:
    print(f"in theory          missed {exact.cdf(RECALL_TARGET):.1%}, mean {exact.mean():.3f}, SD {exact.std():.3f}")
else:
    print("no threshold passes the rule on this validation set, so the lowest score is used")
plt.show()
