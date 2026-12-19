"""Entropy, cross-entropy and KL divergence of two small distributions.

Measures how surprising a true distribution p is, what it costs to expect q instead, and how much a
biased coin flip tells you.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P_PEAK = 2           # most likely outcome of the true distribution p, 1 to 6
P_SHARPNESS = 0.9    # 0 (uniform) to 3
Q_PEAK = 4           # the same for the model q
Q_SHARPNESS = 0.6
HEADS = 0.9          # P(heads) of the coin in the lower plot, 0.01 to 0.99

OUTCOMES = np.arange(1, 7)


def distribution(peak, sharpness):
    """A bell shape over the six outcomes, scaled so that it sums to 1."""
    weight = np.exp(-sharpness * (OUTCOMES - peak) ** 2 / 2)
    return weight / weight.sum()


def surprise(p):
    """Information of an outcome with probability p, in bits."""
    return -np.log2(p)


def cross_entropy(p, q):
    """Average surprise when q is expected but p happens."""
    return np.sum(p * surprise(q))


def entropy(p):
    """Average surprise when the true probabilities are known."""
    return cross_entropy(p, p)


def kl(p, q):
    """Extra bits paid for expecting q instead of p."""
    return np.sum(p * np.log2(p / q))


# --- compute ------------------------------------------------------------
p = distribution(P_PEAK, P_SHARPNESS)
q = distribution(Q_PEAK, Q_SHARPNESS)
b = np.linspace(0.001, 0.999, 500)
binary_entropy = b * surprise(b) + (1 - b) * surprise(1 - b)
coin = np.array([HEADS, 1 - HEADS])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["bars", "bars"], ["bits", "coin"]], figsize=(9, 7), height_ratios=[1.25, 1],
                             layout="constrained")
ax["bars"].bar(OUTCOMES - 0.18, p, 0.34, color="C0", label="true distribution p (labels: surprise in bits)")
ax["bars"].bar(OUTCOMES + 0.18, q, 0.34, color="C1", label="model q")
for x, height in zip(OUTCOMES, p):
    ax["bars"].annotate(f"{surprise(height):.1f}", (x - 0.18, height), (0, 3), textcoords="offset points",
                        ha="center", fontsize=9, color="0.35")
ax["bars"].set(title="what happens (p) and what the model expects (q)", xlabel="outcome",
               ylabel="probability", ylim=(0, min(1.08, 1.3 * max(p.max(), q.max()))))
ax["bars"].legend()

rows = [("q happens,\np expected", q, p), ("p happens,\nq expected", p, q)]
for i, (name, true, model) in enumerate(rows):
    unavoidable, wasted = entropy(true), kl(true, model)
    ax["bits"].barh(i, unavoidable, 0.55, color="C2", label="entropy: unavoidable" if i == 0 else None)
    ax["bits"].barh(i, wasted, 0.55, left=unavoidable, color="C7",
                    label="KL divergence: wasted" if i == 0 else None)
    ax["bits"].text(unavoidable + wasted, i, f" {unavoidable + wasted:.2f}", va="center", fontsize=9)
ax["bits"].axvline(np.log2(6), ymax=0.62, color="k", ls="--", lw=1, label="log₂ 6: largest possible entropy")
ax["bits"].set(title="cross-entropy = entropy + KL", xlabel="bits per outcome", yticks=[0, 1],
               yticklabels=[name for name, *_ in rows], ylim=(-0.5, 2.6))
ax["bits"].margins(x=0.12)
ax["bits"].legend(loc="upper left")

ax["coin"].plot(b, binary_entropy, color="C2", lw=2.2)
ax["coin"].plot(HEADS, entropy(coin), "o", color="C2", mec="k", ms=8)
ax["coin"].set(title=f"coin with P(heads) = {HEADS:g}: {entropy(coin):.3f} bits per flip", xlabel="P(heads)",
               ylabel="entropy (bits)", ylim=(0, 1.05))

print(f"H(p)   entropy                {entropy(p):.3f} bits   (largest possible: {np.log2(6):.3f})")
print(f"H(p,q) cross-entropy          {cross_entropy(p, q):.3f} bits")
print(f"KL(p||q)                      {kl(p, q):.3f} bits")
print(f"KL(q||p)                      {kl(q, p):.3f} bits")
print(f"perplexity 2^H(p,q)           {2 ** cross_entropy(p, q):.5g}")
print(f"coin: H = {entropy(coin):.3f} bits, heads {surprise(HEADS):.2f} bits,"
      f" tails {surprise(1 - HEADS):.2f} bits")
plt.show()
