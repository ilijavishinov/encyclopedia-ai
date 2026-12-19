"""Precision, recall, F1 and F-beta.

Computes the exact precision-recall trade-off of a calibrated model and the
probability threshold that gives the best F-beta score.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
BETA = 1.0         # how much recall counts compared with precision, 0.25 to 4
PREVALENCE = 0.1   # share of positives, 0.01 to 0.5
SEPARATION = 2.0   # distance between the two score distributions, 0.5 to 4
THRESHOLD = 0.5    # flag if the predicted probability is at least this


def rates(score_cut):
    """Expected shares of all cases: true positives and flagged, if scores above the cut are flagged."""
    true_positive = PREVALENCE * norm.sf(score_cut - SEPARATION)   # positives score N(SEPARATION, 1)
    false_positive = (1 - PREVALENCE) * norm.sf(score_cut)         # negatives score N(0, 1)
    return true_positive, true_positive + false_positive


def score_cut(t):
    """Score at which the calibrated probability P(positive | score) equals t."""
    logit, prior = np.log(t / (1 - t)), np.log(PREVALENCE / (1 - PREVALENCE))
    return (logit - prior + SEPARATION**2 / 2) / SEPARATION


def precision_recall(t):
    tp, flagged = rates(score_cut(t))
    return tp / flagged, tp / PREVALENCE


def f_beta(precision, recall, beta=BETA):
    """Weighted harmonic mean: stays low unless both are decent."""
    return (1 + beta**2) * precision * recall / (beta**2 * precision + recall)


# --- compute ------------------------------------------------------------
P, R = precision_recall(THRESHOLD)
t = np.arange(1, 4000) / 4000
precision, recall = precision_recall(t)
scores = f_beta(precision, recall)
best = scores.argmax()
rule = scores[best] / (1 + BETA**2)               # theory: the best threshold is F* / (1 + beta^2)
flag_all = f_beta(PREVALENCE, 1.0)

# --- draw ---------------------------------------------------------------
name = "F1" if BETA == 1 else f"F{BETA:g}"
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8.5), height_ratios=[1.3, 1], layout="constrained")
r, p = np.meshgrid(np.linspace(0.001, 1, 200), np.linspace(0.001, 1, 200))
surface = f_beta(p, r)
top.contourf(r, p, surface, levels=np.linspace(0, 1, 11), cmap="Blues", alpha=0.45)
lines = top.contour(r, p, surface, levels=[0.2, 0.4, 0.6, 0.8], colors="0.4", linewidths=1)
top.clabel(lines, fmt=lambda v: f"{name} = {v:.1f}", fontsize=8)
cuts = np.linspace(-5, SEPARATION + 5, 400)
tp, flagged = rates(cuts)
top.plot(tp / PREVALENCE, tp / flagged, color="C0", lw=2.4, label="precision–recall curve")
top.plot(R, P, "ko", ms=7, label=f"your threshold {THRESHOLD}")
top.plot(recall[best], precision[best], "o", color="C1", ms=11, mfc="none", mew=2.5, label=f"best {name}")
top.plot(1, PREVALENCE, "o", color="C3", ms=9, clip_on=False, label="flag everything")
top.set(title=f"precision–recall plane (shade = {name})", xlabel="recall", ylabel="precision",
        xlim=(0, 1), ylim=(0, 1.02))
top.grid(False)
top.legend(loc="center left", bbox_to_anchor=(1, 0.5))

bottom.plot(t, precision, color="C2", lw=2, label="precision")
bottom.plot(t, recall, color="C6", lw=2, label="recall")
bottom.plot(t, scores, color="C0", lw=2.6, label=name)
bottom.axvline(rule, color="C1", ls="--", lw=1.8, label=f"theory: {name}*/(1 + β²)")
bottom.axvline(THRESHOLD, color="k", lw=1.3, label="your threshold")
bottom.set(title="scores at every threshold", xlabel="threshold t on the predicted probability",
           ylabel="score", xlim=(0, 1), ylim=(0, 1.02))
bottom.legend(loc="center left", bbox_to_anchor=(1, 0.5))

print(f"threshold {THRESHOLD}, prevalence {PREVALENCE:.0%}, AUC {norm.cdf(SEPARATION / np.sqrt(2)):.2f}")
print(f"precision                {P:.1%}")
print(f"recall                   {R:.1%}")
print(f"{name + ' at your threshold':<25}{f_beta(P, R):.3f}")
print(f"arithmetic mean          {(P + R) / 2:.3f}")
print(f"{'best ' + name:<25}{scores[best]:.3f} at threshold {t[best]:.3f} "
      f"(precision {precision[best]:.0%}, recall {recall[best]:.0%})")
print(f"theory for its threshold {rule:.3f}")
print(f"{name + ' of flagging all':<25}{flag_all:.3f}")
plt.show()
