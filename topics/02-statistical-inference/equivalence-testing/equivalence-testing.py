"""Equivalence testing with two one-sided tests (TOST).

Simulates studies that compare two groups, sorts each into "equivalent", "different",
"trivially different" or "inconclusive", and computes the chance of each claim.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
TRUE_DIFFERENCE = 0.0  # in units of the noise sd
MARGIN = 0.5           # differences smaller than this do not matter in practice
N = 20                 # sample size per group
SEED = 1
STUDIES = 4000
SHOWN = 40             # studies drawn in the upper plot


def tost(estimate, se, df):
    """p-value of the equivalence claim: the larger of the two one-sided p-values."""
    above_lower_edge = t_dist.sf((estimate + MARGIN) / se, df)
    below_upper_edge = t_dist.sf((MARGIN - estimate) / se, df)
    return np.maximum(above_lower_edge, below_upper_edge)


def chances(n):
    """Exact probabilities of claiming equivalence and of finding a significant difference.

    The estimated noise is itself random, so average over 200 equally likely values of it.
    """
    df = 2 * np.asarray(n, float)[..., None] - 2
    noise = np.sqrt(chi2.ppf((np.arange(200) + 0.5) / 200, df) / df)
    se = np.sqrt(4 / (df + 2))
    t = t_dist.ppf(0.95, df) * noise
    inside = norm.cdf((MARGIN - TRUE_DIFFERENCE) / se - t) - norm.cdf((-MARGIN - TRUE_DIFFERENCE) / se + t)
    z, t = TRUE_DIFFERENCE / se, t_dist.ppf(0.975, df) * noise
    return np.maximum(0, inside).mean(-1), (norm.cdf(z - t) + norm.cdf(-z - t)).mean(-1)


# --- simulate -----------------------------------------------------------
rng = np.random.default_rng(SEED)
a = rng.normal(size=(STUDIES, N))
b = rng.normal(TRUE_DIFFERENCE, 1, size=(STUDIES, N))
estimate = b.mean(1) - a.mean(1)
se = np.sqrt((a.var(1, ddof=1) + b.var(1, ddof=1)) / N)
df = 2 * N - 2
p_equivalent = tost(estimate, se, df)
p_different = 2 * t_dist.sf(np.abs(estimate) / se, df)

equivalent, different = p_equivalent < 0.05, p_different < 0.05
outcomes = {"equivalent": equivalent & ~different, "different, but trivially small": equivalent & different,
            "different": ~equivalent & different, "inconclusive": ~equivalent & ~different}
needed = 2 * ((norm.ppf(0.95) + norm.ppf(0.90)) / MARGIN)**2    # 80% power if the truth is 0

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), layout="constrained", height_ratios=[1.6, 1])
half_width = t_dist.ppf(0.95, df) * se                          # the 90% interval matches the two 5% tests
row = np.arange(SHOWN)[::-1]
top.axvspan(-MARGIN, MARGIN, color="C2", alpha=0.15, label="equivalence zone")
for (name, member), color in zip(outcomes.items(), ["C0", "C6", "C1", "0.5"]):
    i = np.flatnonzero(member[:SHOWN])
    top.errorbar(estimate[i], row[i], xerr=half_width[i], fmt="o", ms=4, color=color, label=name)
top.axvline(0, color="k", lw=0.8)
if TRUE_DIFFERENCE:
    top.axvline(TRUE_DIFFERENCE, color="C7", ls="--", label="true difference")
top.set(title=f"{SHOWN} studies with {N} per group", xlabel="estimated difference with its 90% interval", yticks=[])
top.legend(loc="upper left", bbox_to_anchor=(1, 1))

sizes = np.geomspace(5, 2000, 300)
for curve, color, name in zip(chances(sizes), ["C0", "C1"], ["equivalence shown", "significant difference from 0"]):
    bottom.plot(sizes, curve, color, lw=2.2, label=name)
bottom.axhline(0.05, color="0.5", ls="--", lw=1)
bottom.axvline(N, color="0.5", ls=":", lw=1)
bottom.set(xscale="log", xlabel="sample size per group", ylabel="probability", ylim=(0, 1.03),
           title=f"true difference {TRUE_DIFFERENCE}, margin {MARGIN}")
bottom.legend(loc="center left")

for name, member in outcomes.items():
    print(f"{name:<32}{member.mean():6.1%}")
print("theory: P(equivalence shown) = {:.1%}, P(significant difference) = {:.1%}".format(*chances(N)))
print(f"first study: difference {estimate[0]:.2f}, TOST p = {p_equivalent[0]:.4f}, t-test p = {p_different[0]:.4f}")
print(f"n per group for 80% power if the true difference is 0: {np.ceil(needed):.0f}")
plt.show()
