"""Cost-sensitive decisions.

Puts a price on misses and false alarms, finds the threshold with the lowest
bill on simulated cases and compares it with the closed-form Bayes threshold.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
COST_MISS = 10         # cost of a false negative, 1 to 50
COST_FALSE_ALARM = 1   # cost of a false positive, 1 to 50
PREVALENCE = 0.1       # share of positives, 0.02 to 0.5
THRESHOLD = 0.5        # act if the predicted probability is at least this
SEED = 2
N, SEPARATION = 4000, 2.0


def confusion(t):
    flagged = p >= t
    tp, fp = np.sum(flagged & (y == 1)), np.sum(flagged & (y == 0))
    return tp, fp, y.sum() - tp, N - y.sum() - fp


def cost(t):
    """Average bill per case. Correct decisions are free."""
    _, fp, fn, _ = confusion(t)
    return (COST_FALSE_ALARM * fp + COST_MISS * fn) / N


# --- compute ------------------------------------------------------------
# A calibrated toy model: scores are normal, SEPARATION apart, and p is the exact P(y = 1 | score).
rng = np.random.default_rng(SEED)
y = (rng.random(N) < PREVALENCE).astype(int)
score = rng.normal(SEPARATION * y, 1)
logit = np.log(PREVALENCE / (1 - PREVALENCE)) + SEPARATION * score - SEPARATION**2 / 2
p = 1 / (1 + np.exp(-logit))

bayes = COST_FALSE_ALARM / (COST_FALSE_ALARM + COST_MISS)   # acting and waiting cost the same at this p
thresholds = np.linspace(0.005, 0.995, 199)
bill = np.array([cost(t) for t in thresholds])
best = thresholds[bill.argmin()]

share = y.mean()
treat_all, treat_none = COST_FALSE_ALARM * (1 - share), COST_MISS * share
tp, fp, fn, tn = confusion(THRESHOLD)
tpr, fpr = tp / (tp + fn), fp / (fp + tn)
hit = y[np.argsort(-p)]
roc_tpr, roc_fpr = np.cumsum(hit) / hit.sum(), np.cumsum(1 - hit) / (1 - hit).sum()
slope = COST_FALSE_ALARM * (1 - share) / (COST_MISS * share)   # all points on such a line cost the same

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cost", "cost"], ["roc", "bill"]], figsize=(9, 7.5), layout="constrained")
ax["cost"].plot(thresholds, bill, color="C0", lw=2.4, label="cost of acting above t")
ax["cost"].axhline(treat_none, color="C3", ls="--", label="never act")
ax["cost"].axhline(treat_all, color="C6", ls="--", label="always act")
ax["cost"].axvline(bayes, color="C2", ls="--", label=f"Bayes threshold {bayes:.3f}")
ax["cost"].plot(best, bill.min(), "o", color="C2", ms=8, label=f"cheapest on these data {best:.3f}")
ax["cost"].axvline(THRESHOLD, color="k", lw=1.3)
ax["cost"].plot(THRESHOLD, cost(THRESHOLD), "ko", label=f"your threshold {THRESHOLD}")
ax["cost"].set(title="cost of every threshold", xlabel="threshold t on the predicted probability",
               ylabel="cost per case", xlim=(0, 1), ylim=(0, 1.12 * bill.max()))
ax["cost"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)

ax["roc"].plot([0, *roc_fpr], [0, *roc_tpr], color="C0", lw=2.2, label="ROC curve")
ax["roc"].axline((fpr, tpr), slope=slope, color="C1", ls="--", label="same cost as your threshold")
ax["roc"].plot(fpr, tpr, "ko", label="your threshold")
ax["roc"].set(title="ROC space", xlabel="false positive rate", ylabel="true positive rate",
              xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
ax["roc"].legend(loc="lower right")

ax["bill"].imshow([[1, 0], [0, 1]], cmap="RdYlGn", vmin=-0.8, vmax=1.8, alpha=0.5)
for row, col, text in [(0, 0, f"{tp} TP\nfree"), (0, 1, f"{fn} FN\n× {COST_MISS} = {fn * COST_MISS}"),
                       (1, 0, f"{fp} FP\n× {COST_FALSE_ALARM} = {fp * COST_FALSE_ALARM}"),
                       (1, 1, f"{tn} TN\nfree")]:
    ax["bill"].text(col, row, text, ha="center", va="center", fontsize=12)
ax["bill"].set(title=f"bill at t = {THRESHOLD}: {cost(THRESHOLD) * N:.0f} for {N} cases", xticks=[0, 1],
               xticklabels=["act", "do not act"], yticks=[0, 1], yticklabels=["actual +", "actual −"])
ax["bill"].grid(False)

print(f"a miss costs {COST_MISS}, a false alarm {COST_FALSE_ALARM}, prevalence {PREVALENCE:.0%}")
print(f"{'':<26}threshold   cost per case")
for name, t in [("your threshold", THRESHOLD), ("Bayes threshold", bayes), ("cheapest on these data", best)]:
    print(f"{name:<26}{t:>7.3f}{cost(t):>14.3f}")
trivial = "all" if treat_all < treat_none else "none"
print(f"{'best trivial rule':<26}{trivial:>7}{min(treat_all, treat_none):>14.3f}")
print(f"accuracy at your threshold {(tp + tn) / N:.1%}")
plt.show()
