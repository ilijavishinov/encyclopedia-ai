"""Classification metrics: confusion matrix, ROC and precision-recall.

Scores 2000 simulated cases, counts the four outcomes at one threshold and
then sweeps the threshold to trace the ROC and the precision-recall curve.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
THRESHOLD = 1.2    # predict positive if score >= threshold, -4 to 6
SEPARATION = 1.8   # distance between the two classes (d'), 0 to 4
PREVALENCE = 0.3   # fraction of positives, 0.01 to 0.9
SEED = 2
N = 2000


def confusion(score, y, t):
    flagged = score >= t
    tp, fp = np.sum(flagged & (y == 1)), np.sum(flagged & (y == 0))
    return tp, fp, np.sum(y == 1) - tp, np.sum(y == 0) - fp


def f1_score(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)     # the same as the harmonic mean of precision and recall


def sweep(score, y):
    """Lower the threshold past one case at a time, from the highest score to the lowest."""
    hit = y[np.argsort(-score)]
    tp, fp = np.cumsum(hit), np.cumsum(1 - hit)
    return tp / tp[-1], fp / fp[-1], tp / (tp + fp)


def normal_pdf(x, mean):
    return np.exp(-0.5 * (x - mean) ** 2) / np.sqrt(2 * np.pi)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
positives = max(5, round(N * PREVALENCE))
y = np.r_[np.ones(positives, int), np.zeros(N - positives, int)]
score = rng.normal(SEPARATION * y, 1)

tp, fp, fn, tn = confusion(score, y, THRESHOLD)
precision, recall, fpr = tp / max(1, tp + fp), tp / (tp + fn), fp / (fp + tn)
mcc = (tp * tn - fp * fn) / np.sqrt(max(1.0, float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))

tpr_curve, fpr_curve, precision_curve = sweep(score, y)
auc = np.sum(np.diff(fpr_curve, prepend=0) * tpr_curve)                # area under the ROC staircase
average_precision = np.sum(np.diff(tpr_curve, prepend=0) * precision_curve)
# the same number from its meaning: how often does a positive outrank a negative?
pairs = (score[y == 1][:, None] > score[y == 0]).mean()

candidates = np.linspace(-4, 6, 201)
f1_values = [f1_score(*confusion(score, y, t)[:3]) for t in candidates]
best_t = candidates[np.argmax(f1_values)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["scores"] * 5 + ["counts"] * 3, ["roc"] * 4 + ["pr"] * 4], figsize=(9, 7.5),
                             height_ratios=[1, 1.5], layout="constrained")
s = np.linspace(-4, 6, 400)
negative, positive = (1 - PREVALENCE) * normal_pdf(s, 0), PREVALENCE * normal_pdf(s, SEPARATION)
ax["scores"].plot(s, negative, color="C0", lw=2, label="negatives")
ax["scores"].plot(s, positive, color="C2", lw=2, label="positives")
ax["scores"].fill_between(s, negative, where=s >= THRESHOLD, color="C1", alpha=0.3, label="false positives")
ax["scores"].fill_between(s, positive, where=s <= THRESHOLD, color="C3", alpha=0.35, label="false negatives")
ax["scores"].axvline(THRESHOLD, color="k", lw=2)
ax["scores"].set(title="scores and threshold", xlabel="classifier score", ylabel="density", ylim=(0, None))
ax["scores"].legend(loc="upper left")

ax["counts"].imshow([[1, 0], [0, 1]], cmap="RdYlGn", vmin=-0.8, vmax=1.8, alpha=0.5)
for row, col, text in [(0, 0, f"{tp}\nTP"), (0, 1, f"{fn}\nFN"), (1, 0, f"{fp}\nFP"), (1, 1, f"{tn}\nTN")]:
    ax["counts"].text(col, row, text, ha="center", va="center", fontsize=13)
ax["counts"].set(title="confusion matrix", xticks=[0, 1], xticklabels=["predicted +", "predicted −"],
                 yticks=[0, 1], yticklabels=["actual +", "actual −"])
ax["counts"].grid(False)

ax["roc"].plot([0, *fpr_curve], [0, *tpr_curve], color="C0", lw=2.2)
ax["roc"].plot([0, 1], [0, 1], "--", color="0.6", label="random guessing")
ax["roc"].plot(fpr, recall, "ko", ms=8, label="current threshold")
ax["roc"].set(title=f"ROC curve (AUC {auc:.3f})", xlabel="false positive rate", ylabel="recall (TPR)")
ax["pr"].plot(tpr_curve, precision_curve, color="C2", lw=2.2)
ax["pr"].axhline(positives / N, color="0.6", ls="--", label="random guessing")
ax["pr"].plot(recall, precision, "ko", ms=8, label="current threshold")
ax["pr"].set(title=f"PR curve (AP {average_precision:.3f})", xlabel="recall", ylabel="precision")
for key, place in [("roc", "lower right"), ("pr", "lower left")]:
    ax[key].set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax[key].legend(loc=place)

print(f"threshold {THRESHOLD}:  TP {tp}  FN {fn}  FP {fp}  TN {tn}")
print(f"accuracy       {(tp + tn) / N:.1%}")
print(f"precision      {precision:.1%}")
print(f"recall (TPR)   {recall:.1%}")
print(f"FPR            {fpr:.1%}")
print(f"F1             {f1_score(tp, fp, fn):.3f}   (best: {max(f1_values):.3f} at threshold {best_t:.2f})")
print(f"MCC            {mcc:.3f}")
print(f"ROC-AUC        {auc:.3f}   (share of positive-negative pairs ranked correctly: {pairs:.3f})")
print(f"average prec.  {average_precision:.3f}")
plt.show()
