"""MCC & Cohen's kappa: agreement beyond chance.

Compares the four cells of a confusion matrix with what two independent raters with the same base
rates would produce, and shows how accuracy, F1, kappa and MCC react when positives become rare.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
PREVALENCE = 0.5     # share of real positives
SENSITIVITY = 0.9    # TPR
SPECIFICITY = 0.9    # TNR
SWAP_LABELS = False  # True: call the other class "positive" (changes F1 only)
# "always negative":             SENSITIVITY = 0, SPECIFICITY = 1
# "high agreement, low kappa":   PREVALENCE = 0.1, SENSITIVITY = 0.5, SPECIFICITY = 0.89


def ratio(a, b):
    """a / b, and 0 where the denominator is zero (the usual convention for MCC and kappa)."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.zeros(a.shape), where=b > 1e-12)


def cells(prevalence):
    """Confusion matrix as shares of all cases: TP, FN, FP, TN."""
    tp = prevalence * SENSITIVITY
    tn = (1 - prevalence) * SPECIFICITY
    return tp, prevalence - tp, 1 - prevalence - tn, tn


def chance_cells(prevalence):
    """The same four cells if the prediction were independent of the truth, with the same base rates."""
    tp, _, fp, _ = cells(prevalence)
    says_positive = tp + fp
    return (prevalence * says_positive, prevalence * (1 - says_positive),
            (1 - prevalence) * says_positive, (1 - prevalence) * (1 - says_positive))


def metrics(prevalence):
    tp, fn, fp, tn = cells(prevalence)
    chance = chance_cells(prevalence)
    observed, expected = tp + tn, chance[0] + chance[3]
    good = tn if SWAP_LABELS else tp
    return {
        "accuracy": observed,
        "F1": ratio(2 * good, 2 * good + fp + fn),
        "Cohen's kappa": ratio(observed - expected, 1 - expected),
        "MCC": ratio(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
    }


# --- compute ------------------------------------------------------------
now = metrics(PREVALENCE)
tp, fn, fp, tn = cells(PREVALENCE)
says_positive = tp + fp
informedness = SENSITIVITY + SPECIFICITY - 1
markedness = float(ratio(tp, says_positive) + ratio(tn, 1 - says_positive) - 1) if 0 < says_positive < 1 else 0.0
prevalences = np.geomspace(0.005, 0.5, 300)
curves = metrics(prevalences)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
left.grid(False)
names, places = ["TP", "FN", "FP", "TN"], [(0, 1), (1, 1), (0, 0), (1, 0)]
for name, value, chance, (x, y) in zip(names, cells(PREVALENCE), chance_cells(PREVALENCE), places):
    left.add_patch(Rectangle((x + 0.02, y + 0.02), 0.96, 0.96, color="0.95"))
    for share, style in [(value, dict(color="C2" if name in ("TP", "TN") else "C1", alpha=0.85)),
                         (chance, dict(fill=False, ec="k", ls="--", lw=1.4))]:
        side = 0.94 * np.sqrt(share)      # the AREA of the square is the share of cases
        left.add_patch(Rectangle((x + 0.5 - side / 2, y + 0.5 - side / 2), side, side, **style))
    box = dict(facecolor="white", alpha=0.75, lw=0, pad=1.5)
    left.text(x + 0.06, y + 0.94, f"{name} {value:.1%}", va="top", weight="bold", bbox=box)
    left.text(x + 0.06, y + 0.06, f"chance {chance:.1%}", color="0.2", bbox=box)
left.set(title="solid area = share of cases, dashed = by chance", xlim=(0, 2), ylim=(0, 2), aspect="equal")
left.set_xticks([0.5, 1.5], ["predicted +", "predicted −"])
left.set_yticks([0.5, 1.5], ["actual −", "actual +"])
left.tick_params(length=0)
left.spines[:].set_visible(False)

for (name, values), style in zip(curves.items(), ["C3-", "C4--", "C0-", "C6-"]):
    right.plot(prevalences, values, style, lw=2.3, label=name)
    right.plot(PREVALENCE, now[name], "o", color=style[:2])
right.axhline(0, color="0.5", lw=1)
right.axvline(PREVALENCE, color="k", ls=":", lw=1.2)
right.set(title=f"sensitivity {SENSITIVITY:.0%}, specificity {SPECIFICITY:.0%}", xscale="log",
          xlabel="prevalence (share of positives)", ylabel="score")
right.set_xticks([0.005, 0.01, 0.03, 0.1, 0.2, 0.5], ["0.5%", "1%", "3%", "10%", "20%", "50%"])
right.minorticks_off()
right.legend()

print(f"prevalence {PREVALENCE:.1%}, sensitivity {SENSITIVITY:.0%}, specificity {SPECIFICITY:.0%}")
for name, value in now.items():
    print(f"{name:<19}{float(value):.3f}")
chance = chance_cells(PREVALENCE)
print(f"chance agreement   {chance[0] + chance[3]:.3f}")
print(f"informedness       {informedness:.3f}")
print(f"markedness         {markedness:.3f}   √(informedness · markedness) = {np.sqrt(max(0, informedness * markedness)):.3f}")
print(f"balanced accuracy  {(SENSITIVITY + SPECIFICITY) / 2:.3f}")
plt.show()
