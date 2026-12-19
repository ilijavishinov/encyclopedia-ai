"""Prompt sensitivity and eval robustness.

Simulates two models on the same benchmark under 48 equivalent prompt variants and
shows how often a single prompt ranks the worse model first, and what averaging fixes.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
TRUE_GAP = 0.15           # ability of model A minus ability of model B (logits)
FORMAT_SENSITIVITY = 0.2  # sd of the effect a prompt format has on a model (logits)
ITEMS = 500               # benchmark questions
AVERAGED = 1              # prompt variants averaged before comparing the models, 1-16
SEED = 7

VARIANTS = 48
DRAWS = 4000              # random choices of AVERAGED variants
rng = np.random.default_rng(SEED)


def flip_rate(gaps):
    """Share of comparisons that put model B first (a tie counts as half)."""
    return np.mean(gaps < 0) + 0.5 * np.mean(gaps == 0)


# --- simulate: rows = prompt variants, columns = items ------------------
difficulty = rng.normal(0, 1.5, ITEMS)
shared = rng.normal(size=VARIANTS)        # a clumsy format hurts both models; this part cancels in A - B
correct = []
for ability in (0.4 + TRUE_GAP / 2, 0.4 - TRUE_GAP / 2):     # model A, then model B
    own = rng.normal(size=VARIANTS)       # the part of the format effect that only this model feels
    logit = ability + FORMAT_SENSITIVITY * (0.5 * shared + own)
    p = 1 / (1 + np.exp(difficulty - logit[:, None]))
    correct.append(rng.random(p.shape) < p)
acc_a, acc_b = correct[0].mean(axis=1), correct[1].mean(axis=1)

gaps = acc_a - acc_b                      # measured gap with each single prompt
picks = rng.random((DRAWS, VARIANTS)).argsort(axis=1)[:, :AVERAGED]     # variants without repetition
averaged_gaps = gaps[picks].mean(axis=1)

# check of the page's formula: flip chance = normal tail beyond the gap, in standard errors
predicted = norm.cdf(-gaps.mean() / gaps.std())

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(8.5, 7.5), layout="constrained")
order = np.argsort(-gaps)
x = np.arange(VARIANTS)
flipped = gaps[order] < 0
top.vlines(x[~flipped], acc_b[order][~flipped], acc_a[order][~flipped], color="0.75")
top.vlines(x[flipped], acc_b[order][flipped], acc_a[order][flipped], color="C7", lw=2.2,
           label="B beats A with this prompt")
top.plot(x, acc_a[order], "o", ms=5, color="C0", label="model A (truly better)")
top.plot(x, acc_b[order], "o", ms=5, color="C1", label="model B")
top.set(title="the same two models under 48 equivalent prompts", xlabel="prompt variant (sorted by A - B)",
        ylabel="accuracy", xticks=[])
top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncols=3)

edge = 110 * max(0.03, abs(gaps).max(), abs(averaged_gaps).max())
bins = np.linspace(-edge, edge, 21)
ax.axvspan(-edge, 0, color="C7", alpha=0.07)
ax.hist(100 * gaps, bins, density=True, color="0.75", label=f"single prompt ({VARIANTS} variants)")
ax.hist(100 * averaged_gaps, bins, density=True, histtype="step", color="C0", lw=2,
        label=f"mean of {AVERAGED} random variants")
ax.axvline(0, color="k", lw=1)
ax.axvline(100 * gaps.mean(), color="C2", ls="--", label=f"gap averaged over all {VARIANTS}")
ax.text(0.01, 0.92, "B ranked first", transform=ax.transAxes, color="0.35")
ax.set(title="what one comparison of the models reports", xlabel="measured gap A - B (accuracy points)",
       ylabel="density", yticks=[], xlim=(-edge, edge))
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9))

for name, acc in [("A", acc_a), ("B", acc_b)]:
    print(f"{name} accuracy range         {acc.min():.1%} to {acc.max():.1%} "
          f"(spread {100 * np.ptp(acc):.1f} points)")
print(f"average gap              {100 * gaps.mean():.2f} points")
print(f"flips, single prompt     {flip_rate(gaps):.0%}   (normal formula: {predicted:.0%})")
print(f"flips, mean of {AVERAGED:<10}{flip_rate(averaged_gaps):.1%}")
print(f"sd of the gap            {100 * gaps.std():.2f} points with 1 prompt, "
      f"{100 * averaged_gaps.std():.2f} with {AVERAGED}")
plt.show()
