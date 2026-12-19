"""Multi-class metrics: macro, micro, weighted averages & top-k accuracy.

Classifies cases from five classes of very different size and compares the averages: a typical case
(micro, weighted) is usually easy, a typical class (macro) may not be.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
IMBALANCE = 1.6     # class k has size proportional to k^-IMBALANCE (0 = equal sizes)
SIGNAL_RAREST = 1.0 # how clearly the rarest class E shows itself (class A has 2.5)
USE_PRIORS = True   # the model knows the class sizes and favours big classes
TOP_K = 1           # k of the highlighted top-k accuracy
SEED = 13
N = 3000
CLASSES = list("ABCDE")
K = len(CLASSES)

rng = np.random.default_rng(SEED)
size = np.arange(1, K + 1) ** -float(IMBALANCE)
size = np.round(N * size / size.sum()).astype(int)
signal = np.linspace(2.5, SIGNAL_RAREST, K)


# --- simulate and classify ----------------------------------------------
y = np.repeat(np.arange(K), size)
# five measurements per case: pure noise, except that measurement y is shifted by signal[y]
x = rng.normal(size=(len(y), K))
x[np.arange(len(y)), y] += signal[y]
# log-likelihood of every class (up to a shared constant); with the log priors this is the best possible classifier
scores = signal * x - signal**2 / 2
if USE_PRIORS:
    scores += np.log(size / N)
predicted = scores.argmax(1)

# --- metrics ------------------------------------------------------------
confusion = np.zeros((K, K), int)           # rows = true class, columns = predicted class
np.add.at(confusion, (y, predicted), 1)
tp = np.diag(confusion)
fp = confusion.sum(0) - tp                  # predicted as this class, but wrong
fn = confusion.sum(1) - tp                  # this class, but predicted as another
precision = tp / np.maximum(tp + fp, 1)
recall = tp / (tp + fn)
f1 = 2 * tp / (2 * tp + fp + fn)

macro = f1.mean()                           # every class counts the same
weighted = (f1 * size).sum() / size.sum()   # every class counts by its size
micro = tp.sum() / (tp.sum() + fp.sum())    # pool all decisions first: this is the accuracy
# position of the true class in the model's ranking (0 = first choice)
rank = (scores > scores[np.arange(len(y)), y][:, None]).sum(1)
top_k = np.array([np.mean(rank < k) for k in range(1, K + 1)])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["matrix", "topk"], ["classes", "classes"]], figsize=(9, 8), layout="constrained")
share = confusion / size[:, None]
ax["matrix"].imshow(share, vmin=0, vmax=1)
ax["matrix"].grid(False)
for i in range(K):
    for j in range(K):
        ax["matrix"].text(j, i, confusion[i, j], ha="center", va="center", color="white" if share[i, j] > 0.5 else "k")
ax["matrix"].set(title="confusion matrix (shade = share of the row)", xlabel="predicted class", ylabel="true class")
ax["matrix"].set_xticks(range(K), CLASSES)
ax["matrix"].set_yticks(range(K), CLASSES)

ks = np.arange(1, K + 1)
bars = ax["topk"].bar(ks, top_k, 0.7, color=["C0" if k == TOP_K else "0.8" for k in ks])
ax["topk"].bar_label(bars, [f"{v:.1%}" for v in top_k])
ax["topk"].set(title="true class among the k best guesses", xlabel="k", ylabel="top-k accuracy", ylim=(0, 1.08))

for shift, values, color, name in [(-0.25, precision, "C2", "precision"), (0, recall, "C6", "recall"), (0.25, f1, "C0", "F1")]:
    ax["classes"].bar(np.arange(K) + shift, values, 0.25, color=color, label=name)
for value, color, style, name in [(macro, "C0", "--", "macro F1"), (weighted, "C4", ":", "weighted F1"),
                                  (micro, "C3", "-", "micro F1 = accuracy")]:
    ax["classes"].axhline(value, color=color, ls=style, lw=2, label=f"{name} = {value:.2f}")
ax["classes"].set(title="per class, and three ways to average", ylabel="score", ylim=(0, 1.05))
ax["classes"].set_xticks(range(K), [f"{c} (n = {n})" for c, n in zip(CLASSES, size)])
ax["classes"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=6)

print("class        " + "".join(f"{c:>7}" for c in CLASSES))
for name, values in [("cases", size), ("precision", precision), ("recall", recall), ("F1", f1)]:
    print(f"{name:<13}" + "".join(f"{v:>7}" if name == "cases" else f"{v:>7.3f}" for v in values))
print(f"\naccuracy (top-1)   {top_k[0]:.3f}")
print(f"micro F1           {micro:.3f}")
print(f"weighted F1        {weighted:.3f}")
print(f"macro F1           {macro:.3f}")
print(f"macro recall       {recall.mean():.3f}   (balanced accuracy)")
print("top-k accuracy     " + ", ".join(f"k={k}: {v:.3f}" for k, v in zip(ks, top_k)))
plt.show()
