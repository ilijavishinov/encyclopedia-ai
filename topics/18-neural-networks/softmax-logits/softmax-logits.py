"""Softmax & logits: from raw scores to probabilities.

Turns five logits into probabilities, shows the cross-entropy gradient and the
effect of the temperature, and compares the naive formula in 32-bit floats with the safe one.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOGITS = {"cat": 2.0, "dog": 1.0, "fox": 0.2, "owl": -0.5, "bee": -1.2}
TEMPERATURE = 1.0      # 0.1 (almost argmax) to 10 (almost uniform)
SHIFT = 0              # constant added to all logits (-120 to 120): changes nothing ...
NAIVE = False          # ... unless softmax is computed naively in 32-bit floats
TRUE_CLASS = "cat"     # cat, dog, fox, owl, bee


def log_sum_exp(z):
    m = z.max()
    return m + np.log(np.exp(z - m).sum())       # the largest exponent is exactly 0: no overflow


def softmax(z):
    return np.exp(z - log_sum_exp(z))


def naive_softmax(z):
    e = np.exp(z.astype(np.float32))             # overflows above 88.7, underflows to 0 below -103
    return e / e.sum()


# --- compute ------------------------------------------------------------
names = list(LOGITS)
z = np.array(list(LOGITS.values())) + SHIFT
true = names.index(TRUE_CLASS)
with np.errstate(all="ignore"):                  # the naive version may produce inf / inf or 0 / 0
    p = naive_softmax(z / TEMPERATURE) if NAIVE else softmax(z / TEMPERATURE)
gradient = p - np.eye(len(z))[true]              # d loss / d (z / T) of the cross-entropy -log p[true]
loss = log_sum_exp(z / TEMPERATURE) - z[true] / TEMPERATURE if np.isfinite(p).all() else np.nan
with np.errstate(all="ignore"):
    entropy = -np.sum(np.where(p > 0, p * np.log(p), 0)) if np.isfinite(p).all() else np.nan
    odds = p[0] / p[1]

# --- draw ---------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9), layout="constrained")
k = np.arange(len(z))
bars = ax1.bar(k, z - SHIFT, 0.6, bottom=SHIFT, color=["C1" if i == true else "C0" for i in k])
ax1.bar_label(bars, [f"{v:.1f}" for v in z], padding=2, fontsize=9)
ax1.axhline(SHIFT, color="0.6", lw=1)
ax1.set(title="logits (orange = true class)", ylim=(SHIFT - 3, SHIFT + 3))

if np.isfinite(p).all():
    bars = ax2.bar(k - 0.17, p, 0.32, color="C0", label=f"softmax(z / {TEMPERATURE:g})")
    ax2.bar_label(bars, [f"{v:.1%}" for v in p], padding=2, fontsize=9)
    ax2.bar(k + 0.17, gradient, 0.32, color="C1", label=f"gradient: p minus one-hot({TRUE_CLASS})")
    ax2.hlines(softmax(z), k - 0.33, k - 0.01, color="k", ls="--", label="probability at T = 1")
    ax2.legend(loc="upper right")
else:
    for i in k:
        ax2.text(i, 0.1, "NaN", ha="center", color="C7", weight="bold", size=14)
ax2.axhline(0, color="0.6", lw=1)
ax2.set(title="probabilities and gradient", ylim=(-1.1, 1.2))
for ax in (ax1, ax2):
    ax.set_xticks(k, names)

temperatures = np.logspace(-1, 1, 200)
ax3.plot(temperatures, [softmax(z / T) for T in temperatures], label=names)
ax3.axvline(TEMPERATURE, color="k", ls=":", lw=1.2)
ax3.axhline(1 / len(z), color="0.6", lw=1)
ax3.set(title="the temperature dial: argmax on the left, uniform on the right", xscale="log",
        xlabel="temperature T", ylabel="probability", ylim=(0, 1.02))
ax3.legend(ncols=5)

print(f"{'class':<8}{'logit':>8}{'prob':>9}{'gradient':>10}")
for row in zip(names, z, p, gradient):
    print("{:<8}{:>8.1f}{:>9.4f}{:>+10.4f}".format(*row))
print(f"top class probability   {p.max():.1%}")
print(f"entropy / log {len(z)}         {entropy / np.log(len(z)):.0%} of the maximum")
print(f"loss -log p({TRUE_CLASS})        {loss:.3f} nats")
print(f"p({names[0]}) / p({names[1]})         {odds:.3f}")
print(f"log-sum-exp             {log_sum_exp(z / TEMPERATURE):.4f}")
plt.show()
