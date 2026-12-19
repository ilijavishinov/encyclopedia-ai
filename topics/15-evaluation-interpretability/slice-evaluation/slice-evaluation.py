"""Slice & subgroup evaluation.

Measures accuracy per slice with error bars, counts false alarms among random
slices, and shows how a change of mix can hide a real improvement.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# --- knobs (same as on the page) ---------------------------------------
D_SHARE = 0.05          # slice D: share of the test data
D_ACCURACY = 0.70       # slice D: true accuracy
CASES = 2000            # size of the test set
D_SHARE_NEXT = 0.30     # share of slice D in next month's traffic
RANDOM_SLICES = False   # True: also test 12 random splits without any real difference
SEED = 44
N_RANDOM = 12
GAIN = 0.03             # model v2 is this much better on every slice

NAMES = ["A", "B", "C", "D"]
ACCURACIES = np.array([0.95, 0.92, 0.88, D_ACCURACY])


def shares(d_share):
    """Slices A-C keep their proportions and share what D leaves."""
    return np.r_[np.array([0.55, 0.28, 0.17]) * (1 - d_share), d_share]


def simulate(rng):
    """For each test case: its slice, whether the model is right, and a meaningless random group."""
    which = rng.choice(4, CASES, p=shares(D_SHARE))
    return which, rng.random(CASES) < ACCURACIES[which], rng.integers(N_RANDOM, size=CASES)


def wilson(correct, n, z=1.96):
    """95% interval for a proportion. Unlike acc ± 2 SE it behaves well for small n."""
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    center = p + z**2 / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (center - half) / (1 + z**2 / n), (center + half) / (1 + z**2 / n)


def measure(right):
    """Size, accuracy and interval of one group of cases."""
    n = len(right)
    return n, right.mean() if n else np.nan, *wilson(right.sum(), n)


# --- compute ------------------------------------------------------------
which, right, random_group = simulate(np.random.default_rng(SEED))
overall = measure(right)
slices = [measure(right[which == s]) for s in range(4)]
randoms = [measure(right[random_group == g]) for g in range(N_RANDOM)] if RANDOM_SLICES else []
flagged = [low > overall[1] or high < overall[1] for _, _, low, high in randoms]

# expected overall accuracy = slice accuracies weighted by the shares
d = np.linspace(0, 0.6, 61)
v1 = np.array([shares(s) @ ACCURACIES for s in d])
v2 = np.array([shares(s) @ np.minimum(1, ACCURACIES + GAIN) for s in d])
v1_now = shares(D_SHARE) @ ACCURACIES
v2_next = shares(D_SHARE_NEXT) @ np.minimum(1, ACCURACIES + GAIN)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9), layout="constrained", height_ratios=[1.3, 1])
rows = [("overall", overall, "k")]
rows += [(f"slice {name}", m, "C7" if name == "D" else "C0") for name, m in zip(NAMES, slices)]
rows += [(f"random {g + 1}", m, "C7" if bad else "0.65") for g, (m, bad) in enumerate(zip(randoms, flagged))]
for i, (name, (n, accuracy, low, high), color) in enumerate(rows):
    top.plot([low, high], [i, i], color=color, lw=3 if i < 5 else 2)
    top.plot(accuracy, i, "o", color=color, ms=8 if i < 5 else 5)
top.plot(ACCURACIES, range(1, 5), "o", ms=12, mfc="none", color="0.4", label="true accuracy")
top.axvline(overall[1], color="k", ls="--", lw=1.2, label="overall accuracy")
top.set_yticks(range(len(rows)), [f"{name} (n={m[0]})" for name, m, _ in rows])
top.invert_yaxis()
top.grid(axis="y", visible=False)
top.set(title="accuracy per slice, with 95% intervals", xlabel="accuracy")
top.legend(loc="upper left")

bottom.plot(d, v1, color="C0", lw=2, label="model v1")
bottom.plot(d, v2, color="C2", lw=2, label=f"model v2: +{100 * GAIN:.0f} points on every slice")
color = "C7" if v2_next < v1_now else "C2"
bottom.annotate("", (D_SHARE_NEXT, v2_next), (D_SHARE, v1_now),
                arrowprops=dict(arrowstyle="->", color=color, ls="--", lw=1.8, shrinkA=5, shrinkB=5))
bottom.plot(D_SHARE, v1_now, "o", color="C0", ms=8)
bottom.plot(D_SHARE_NEXT, v2_next, "o", color="C2", ms=8)
bottom.annotate("v1 this month", (D_SHARE, v1_now), (-2, -30), textcoords="offset points", fontsize=9,
                ha="center")
bottom.annotate("v2 next month", (D_SHARE_NEXT, v2_next), (6, 8), textcoords="offset points", fontsize=9)
bottom.set(title="the overall number depends on the mix", xlabel="share of slice D in the evaluated traffic",
           ylabel="expected overall accuracy", xlim=(0, 0.6))
bottom.legend()
top.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
bottom.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
bottom.yaxis.set_major_formatter(PercentFormatter(1))

n, accuracy, low, high = slices[3]
print(f"overall accuracy        {overall[1]:.1%}")
print(f"slice D                 {accuracy:.1%} on {n} cases (true {D_ACCURACY:.0%})")
print(f"  95% interval          {low:.0%} to {high:.0%}")
print(f"worst-slice accuracy    {np.nanmin([m[1] for m in slices]):.1%}")
if RANDOM_SLICES:
    print(f"random slices flagged   {sum(flagged)} of {N_RANDOM}")
print(f"v1 now -> v2 next month {v1_now:.1%} -> {v2_next:.1%}")
plt.show()
