"""Fairness metrics: what does "treated equally" mean?

Two groups of loan applicants with honest, calibrated scores. Five decision rules, each fair
in one sense, and what every other definition of fairness says about them.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
RULE = "one threshold"       # any key of RULES, shown in the top plots
BREAK_EVEN = 0.6             # a loan pays off if the chance to repay is above this
REPAYS = np.array([0.7, 0.5])      # share of group A and of group B that repays
SEPARATION = np.array([2.0, 1.5])  # distance between repayers and defaulters, in SDs of the score


def logit(p):
    return np.log(p / (1 - p))


def metrics(tpr, fpr):
    """Everything follows from TPR, FPR and the base rate. One column per group."""
    approved = REPAYS * tpr + (1 - REPAYS) * fpr
    return {"approved": approved, "TPR": tpr, "FPR": fpr, "PPV": REPAYS * tpr / np.maximum(approved, 1e-12)}


def rates(threshold):
    """Approve everybody whose chance to repay is above the threshold (given as a logit).

    The score is N(+d/2, 1) for repayers and N(-d/2, 1) for defaulters,
    so the honest probability is sigmoid(logit(base rate) + d * score).
    """
    score = (np.asarray(threshold, float) - logit(REPAYS)) / SEPARATION
    return norm.sf(score - SEPARATION / 2), norm.sf(score + SEPARATION / 2)


def profit(tpr, fpr):
    return np.sum(REPAYS * tpr * (1 - BREAK_EVEN) - (1 - REPAYS) * fpr * BREAK_EVEN)


def equalise(name, value):
    """The two thresholds at which the metric `name` equals `value` in both groups (bisection)."""
    lo, hi = np.full(2, -14.0), np.full(2, 14.0)
    for _ in range(45):
        mid = (lo + hi) / 2
        now = metrics(*rates(mid))[name]
        go_up = now < value if name == "PPV" else now > value    # PPV rises with the threshold, the rest fall
        lo, hi = np.where(go_up, mid, lo), np.where(go_up, hi, mid)
    return (lo + hi) / 2


def best_with_equal(name):
    """Among all threshold pairs with equal `name`, the most profitable one."""
    lowest = REPAYS.max() if name == "PPV" else 0
    pairs = [equalise(name, v) for v in np.linspace(lowest, 1, 402)[1:-1]]
    return rates(max(pairs, key=lambda t: profit(*rates(t))))


def equalized_odds():
    """Both groups must share one point of ROC space: the better group is dragged down to the lower curve."""
    fpr = np.linspace(0, 1, 2001)[1:-1]
    roc = norm.cdf(norm.ppf(fpr)[:, None] + SEPARATION)
    tpr = roc.min(axis=1)
    i = np.argmax([profit(t, f) for t, f in zip(tpr, fpr)])
    lottery = (roc[i] - tpr[i]) / (roc[i] - fpr[i])              # share of decisions made by a coin
    return np.full(2, tpr[i]), np.full(2, fpr[i]), lottery


odds_tpr, odds_fpr, lottery = equalized_odds()
RULES = {
    "one threshold": rates(np.full(2, logit(BREAK_EVEN))),
    "equal approval": best_with_equal("approved"),       # demographic parity
    "equal TPR": best_with_equal("TPR"),                 # equal opportunity
    "equal TPR + FPR": (odds_tpr, odds_fpr),             # equalized odds
    "equal PPV": best_with_equal("PPV"),                 # predictive parity
}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["scores", "roc"], ["gaps", "gaps"]], figsize=(10, 7), layout="constrained")
z = np.linspace(-6, 6, 400)
for g, sign in [(0, 1), (1, -1)]:
    centre, d = logit(REPAYS[g]), SEPARATION[g]
    for share, side, color in [(1 - REPAYS[g], -1, "0.5"), (REPAYS[g], 1, f"C{g}")]:
        density = sign * share * norm.pdf(z, centre + side * d**2 / 2, d)
        ax["scores"].fill_between(z, density, color=color, alpha=0.4)
        ax["scores"].plot(z, density, color=color)
    fpr = np.linspace(0, 1, 300)
    ax["roc"].plot(fpr, norm.cdf(norm.ppf(fpr) + d), color=f"C{g}", label=f"group {'AB'[g]}")
    ax["roc"].plot(RULES[RULE][1][g], RULES[RULE][0][g], "o", color=f"C{g}", ms=10 - 3 * g)
ticks = np.array([0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99])
ax["scores"].set(title="scores of group A (up) and B (down), grey = does not repay", yticks=[],
                 xticks=logit(ticks), xticklabels=[f"{t:.0%}" for t in ticks], xlabel="chance to repay")
ax["scores"].axvline(logit(BREAK_EVEN), color="k", lw=2)
ax["scores"].text(logit(BREAK_EVEN) + 0.1, ax["scores"].get_ylim()[0] * 0.95, "break-even", fontsize=9)
ax["roc"].plot([0, 1], [0, 1], "--", color="0.6", lw=1)
ax["roc"].set(title=f"decisions with rule: {RULE}", xlabel="FPR", ylabel="TPR")
ax["roc"].legend(loc="lower right")

names = ["approved", "TPR", "FPR", "PPV"]
table = {rule: metrics(*r) for rule, r in RULES.items()}
for j, name in enumerate(names):
    gaps = [100 * abs(np.subtract(*table[rule][name])) for rule in RULES]
    bars = ax["gaps"].bar(np.arange(len(RULES)) + (j - 1.5) * 0.19, gaps, 0.18, color=f"C{j + 2}",
                          label=f"gap in {name}")
    ax["gaps"].bar_label(bars, [f"{g:.0f}" for g in gaps], fontsize=8)
ax["gaps"].set(title="difference between the groups, in points: every rule closes some gaps and opens others",
               xticks=range(len(RULES)), xticklabels=RULES)
ax["gaps"].legend(ncols=4, loc="upper center")
ax["gaps"].margins(y=0.2)

best = profit(*RULES["one threshold"])
print(f"{'':<17}" + "".join(f"{n + ' A/B':>14}" for n in names) + "     profit")
for rule, m in table.items():
    cells = "".join(f"{m[n][0]:>8.0%} /{m[n][1]:>4.0%}" for n in names)
    print(f"{rule:<17}{cells}{profit(*RULES[rule]) / best:>11.0%}")
print(f"decisions by lottery under equal TPR + FPR: {lottery[0]:.0%} of A, {lottery[1]:.0%} of B")
plt.show()
