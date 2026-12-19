"""Pretraining data pipelines: filter a simulated web crawl.

Pushes a crawl full of junk and copies through rules, deduplication and a
quality filter, and finds the best threshold for three lengths of training.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KEEP = 1.0           # quality filter: keep the best share of the tokens (0.02 to 1)
BUDGET = 1e10        # tokens the model reads in training (1e9 to 3e12)
NOISE = 0.15         # mistakes of the quality classifier (0 to 0.8)
DEDUP = "minhash"    # none, exact, minhash
RULES = True         # simple rules: language, repetition, URL lists
SEED = 6
GROUPS, CRAWL = 4000, 1e11   # groups of (near-)identical pages; size of the raw crawl in tokens
R_STAR = 15.4                # fitted worth of repetitions (Muennighoff et al., 2023)

# --- the crawl: type, usefulness, length and copies of every page ---------
rng = np.random.default_rng(SEED)
kind = rng.choice(3, GROUPS, p=[.40, .45, .15])            # 0 junk, 1 ordinary, 2 good
u = rng.random(GROUPS)
useful = np.choose(kind, [.15 * u, .25 + .4 * u, .8 + .2 * u])
length = rng.lognormal(6.3, .9, GROUPS)
many = np.minimum(100, 1 + np.ceil(rng.random(GROUPS) ** (-1 / 1.3)))
copies = np.where(rng.random(GROUPS) < .7, 1, many)        # 30% of the groups have copies
similarity = np.where(rng.random(GROUPS) < .4, 1, rng.uniform(.5, 1, GROUPS))
length *= CRAWL / (length * copies).sum()                  # scale the toy crawl to 100 billion tokens


def pair_found(s):
    """Probability that deduplication notices a copy with similarity s."""
    if DEDUP == "none":
        return np.zeros_like(s)
    if DEDUP == "exact":
        return (s == 1).astype(float)
    return 1 - (1 - s**8) ** 14                            # MinHash: 14 bands of 8 numbers


def worth(n):
    """What reading the same text n times is worth, in readings of new text."""
    return np.where(n <= 1, n, 1 + R_STAR * (1 - np.exp(-(np.maximum(n, 1) - 1) / R_STAR)))


# --- the pipeline ----------------------------------------------------------
passes_rules = rng.random(GROUPS) > np.choose(kind, [.6, .05, .03]) if RULES else np.full(GROUPS, True)
left = 1 + (copies - 1) * (1 - pair_found(similarity))     # copies left after deduplication
score = useful + NOISE * rng.normal(size=GROUPS)
order = np.flatnonzero(passes_rules)[np.argsort(-score[passes_rules])]   # best score first
share_before = np.r_[0, np.cumsum(length[order] * left[order])[:-1]] / (length[order] * left[order]).sum()


def train(keep, budget):
    """Size of the training set, passes over it, effective tokens and loss."""
    i = order[share_before < keep - 1e-9]
    size = (length[i] * left[i]).sum()
    passes = budget / size
    effective = (useful[i] * length[i] * worth(left[i] * passes)).sum()
    return size, passes, effective, 1.69 + 411 / effective**.28


shares = np.linspace(.02, 1, 50)
budgets = [BUDGET / 10, BUDGET, BUDGET * 10]
curves = [np.array([train(k, b)[3] for k in shares]) for b in budgets]

# --- draw ---------------------------------------------------------------
fig, (top, mid, low) = plt.subplots(3, 1, figsize=(8, 9), height_ratios=[1, 1, 1.4], layout="constrained")
everything, kept = np.arange(GROUPS), order[share_before < KEEP - 1e-9]
stages = [("raw crawl", everything, copies), ("after rules", order, copies),
          ("deduplicated", order, left), ("quality filter", kept, left)]
colors, names = ["C7", "C3", "C2"], ["junk", "ordinary pages", "good pages"]
for row, (name, i, n) in enumerate(stages):
    x = 0
    for t in range(3):
        tokens = length[i][kind[i] == t].sum() / 1e9
        top.barh(row, tokens, .65, x, color=colors[t], label=names[t] if row == 0 else None)
        x += tokens
    extra = (length[i] * (n[i] - 1)).sum() / 1e9
    top.barh(row, extra, .65, x, color="0.75", label="extra copies" if row == 0 else None)
top.set_yticks(range(4), [s[0] for s in stages])
top.invert_yaxis()
top.set_xlabel("billion tokens")
top.legend(ncols=2, loc="lower right")

mid.hist([score[order][kind[order] == t] for t in range(3)], 46, stacked=True, color=colors,
         weights=[(length * left)[order][kind[order] == t] / 1e9 for t in range(3)])
mid.axvline(score[kept].min(), color="k", lw=2)
mid.set(xlabel="quality score (pages left of the line are removed)", ylabel="billion tokens")

for b, curve, color in zip(budgets, curves, ["C6", "C0", "C1"]):
    low.plot(shares * 100, curve, color=color, label=f"reads {b / 1e9:g} billion tokens")
    low.plot(shares[curve.argmin()] * 100, curve.min(), "o", color=color)
low.axvline(KEEP * 100, color="k", ls=":")
low.set(xlabel="% of the tokens kept by the quality filter (dot = best)", ylabel="loss of the trained model",
        ylim=(None, min(max(c.max() for c in curves), min(c.min() for c in curves) + 3) + .05))
low.legend()

size, passes, effective, loss = train(KEEP, BUDGET)
print(f"extra copies in the crawl  {(length * (copies - 1)).sum() / CRAWL:.0%}")
print(f"training set               {size / 1e9:.1f} billion tokens, read {passes:.2f} times")
print(f"effective tokens           {effective / 1e9:.1f} billion ({effective / BUDGET:.0%} of the reading)")
print(f"loss                       {loss:.3f}")
for b, curve in zip(budgets, curves):
    print(f"best share to keep for {b / 1e9:6g} billion tokens: {shares[curve.argmin()]:4.0%}  (loss {curve.min():.3f})")
plt.show()
