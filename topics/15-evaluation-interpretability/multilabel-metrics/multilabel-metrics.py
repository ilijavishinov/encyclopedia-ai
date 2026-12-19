"""Multi-label metrics.

Scores a simulated multi-label classifier at every threshold with Hamming loss,
subset accuracy, example-based F1, Jaccard, micro F1 and macro F1.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# --- knobs (same as on the page) ---------------------------------------
LABELS = 8        # number of labels L, 2 .. 20
DENSITY = 0.2     # average share of labels that are on
QUALITY = 2.0     # separation d between the scores of "on" and "off" labels
THRESHOLD = 0.5   # predict a label when its probability is at least this
CASES = 600
SEED = 65
SHOW = 12         # cases drawn in the upper plot


def simulate(rng):
    """True labels Y and predicted probabilities P, both CASES x LABELS."""
    frequency = label_frequency()
    Y = (rng.random((CASES, LABELS)) < frequency).astype(int)
    score = rng.normal(QUALITY * Y, 1)
    # exact posterior for this toy model, so the probabilities are calibrated
    logit = np.log(frequency / (1 - frequency)) + QUALITY * score - QUALITY**2 / 2
    return Y, 1 / (1 + np.exp(-logit))


def label_frequency():
    j = np.arange(LABELS)                          # later labels are rarer
    return np.minimum(0.9, DENSITY * (1.8 * (1 - (j + 0.5) / LABELS) + 0.1))


def ratio(a, b):
    """a / b, and 1 where both are 0 (nothing to find and nothing predicted: perfect)."""
    return np.divide(a, b, out=np.ones(np.shape(b)), where=np.asarray(b) > 0)


def metrics(Y, Yhat):
    hits = Y * Yhat
    per_case = ratio(2 * hits.sum(1), Y.sum(1) + Yhat.sum(1))      # rows: one score per case
    union = np.maximum(Y, Yhat).sum(1)
    per_label = ratio(2 * hits.sum(0), Y.sum(0) + Yhat.sum(0))     # columns: 2TP / (2TP + FP + FN)
    return {
        "Hamming loss": np.mean(Y != Yhat),
        "subset accuracy": np.mean((Y == Yhat).all(1)),
        "example F1": per_case.mean(),
        "Jaccard": ratio(hits.sum(1), union).mean(),
        "micro F1": 2 * hits.sum() / (Y.sum() + Yhat.sum()),       # pool all cells, then one F1
        "macro F1": per_label.mean(),
    }


# --- compute ------------------------------------------------------------
Y, P = simulate(np.random.default_rng(SEED))
now = metrics(Y, P >= THRESHOLD)
thresholds = np.linspace(0.02, 0.98, 49).round(2)
curves = [metrics(Y, P >= t) for t in thresholds]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8.5), layout="constrained", height_ratios=[1.1, 1])
shown, guess = Y[:SHOW], (P[:SHOW] >= THRESHOLD).astype(int)
kinds = {"TN": "0.93", "FP (off, predicted)": "C1", "FN (on, missed)": "C7", "TP (on, predicted)": "C2"}
top.imshow(2 * shown + guess, cmap=ListedColormap(list(kinds.values())), vmin=0, vmax=3, aspect="auto")
top.set_xticks(np.arange(LABELS + 1) - 0.5, minor=True)
top.set_yticks(np.arange(SHOW + 1) - 0.5, minor=True)
top.grid(False)
top.grid(which="minor", color="white", lw=2)
top.tick_params(which="both", length=0)
top.spines[:].set_visible(False)
case_f1 = ratio(2 * (shown * guess).sum(1), shown.sum(1) + guess.sum(1))
for i, f1 in enumerate(case_f1):
    exact = (shown[i] == guess[i]).all()
    top.text(LABELS - 0.4, i, "exact" if exact else f"F1 {f1:.2f}", va="center", fontsize=9,
             color="C2" if exact else "0.3", weight="bold" if exact else "normal")
top.set_xticks(range(LABELS), range(1, LABELS + 1))
top.set_yticks(range(SHOW), [f"case {i + 1}" for i in range(SHOW)])
top.set(title=f"first {SHOW} cases at threshold {THRESHOLD}", xlabel="label",
        xlim=(-0.5, LABELS * 1.13 - 0.5))
top.legend(handles=[Patch(color=c, label=k) for k, c in kinds.items()], ncols=4,
           loc="upper center", bbox_to_anchor=(0.5, -0.13))

for name, color, style in [("Hamming loss", "C3", "-"), ("subset accuracy", "C6", "-"),
                           ("example F1", "C0", "-"), ("micro F1", "C2", "-"), ("macro F1", "C4", "--")]:
    values = np.array([c[name] for c in curves])
    if name == "Hamming loss":
        name, values = "1 − Hamming loss", 1 - values
    best = values.argmax()
    bottom.plot(thresholds, values, style, color=color, lw=2,
                label=f"{name} (best at {thresholds[best]:.2f})")
    bottom.plot(thresholds[best], values[best], "o", color=color)
bottom.axvline(THRESHOLD, color="k", lw=1.2, ls=":", label="chosen threshold")
bottom.set(title="dot = best threshold of each metric", xlabel="threshold t (same for every label)",
           ylabel="score", xlim=(0, 1), ylim=(0, 1.02))
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3)

for name, value in now.items():
    print(f"{name:<18} {value:.3f}")
independent = (1 - now["Hamming loss"]) ** LABELS
print(f"(1 − HL)^L         {independent:.3f}   (subset accuracy if errors were independent)")
print(f"labels per case    {Y.sum(1).mean():.2f}")
plt.show()
