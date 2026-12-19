"""Statistical tests for comparing models: is B really better than A?

Two classifiers are scored on the same test examples. McNemar's test uses only the examples on which
they disagree; a two-sample test ignores the pairing and needs far more data to see the same gain.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import chi2, norm

# --- knobs (same as on the page) ---------------------------------------
GAIN = 0.02          # true accuracy gain of B over A (0 to 0.06)
AGREEMENT = 0.5      # correlation between "A is right" and "B is right" (0 to 0.9)
TEST_SIZE = 1000
SEED = 2
ACCURACY_A = 0.8
SIMULATIONS = 400    # test sets per point of the power curves
OUTCOMES = ["both right", "only A right (b)", "only B right (c)", "both wrong"]


def outcome_probabilities():
    """Joint distribution of (A right, B right) with the chosen accuracies and correlation."""
    a, b = ACCURACY_A, ACCURACY_A + GAIN
    both = min(a, b, a * b + AGREEMENT * np.sqrt(a * (1 - a) * b * (1 - b)))
    return np.array([both, a - both, b - both, 1 - a - b + both])


def mcnemar(counts):
    """Chi-square statistic with continuity correction, and its p-value. Only b and c enter."""
    _, b, c, _ = counts.T
    statistic = (abs(b - c) - 1) ** 2 / np.maximum(b + c, 1) * (b + c > 0)
    return statistic, np.where(b + c > 0, chi2.sf(statistic, 1), 1.0)


def accuracies(counts):
    both, b, c, _ = counts.T
    n = counts.sum(-1)
    return (both + b) / n, (both + c) / n


def unpaired_p(counts):
    """Two-proportion z-test: treats the two accuracies as if they came from different test sets."""
    p_a, p_b = accuracies(counts)
    pooled = (p_a + p_b) / 2
    se = np.sqrt(np.maximum(2 * pooled * (1 - pooled) / counts.sum(-1), 1e-12))
    return 2 * norm.sf(abs(p_b - p_a) / se)


# --- one test set -------------------------------------------------------
rng = np.random.default_rng(SEED)
probabilities = outcome_probabilities()
examples = rng.choice(4, size=TEST_SIZE, p=probabilities)
counts = np.bincount(examples, minlength=4)
_, b, c, _ = counts
statistic, p_paired = mcnemar(counts)
p_a, p_b = accuracies(counts)
gain = (c - b) / TEST_SIZE
se_paired = np.sqrt(b + c - (c - b) ** 2 / TEST_SIZE) / TEST_SIZE
se_unpaired = np.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / TEST_SIZE)

# --- power: how often does each test say "significant"? ------------------
sizes = np.geomspace(50, 20000, 15).round().astype(int)
power = []
for n in [*sizes, TEST_SIZE]:
    many = rng.multinomial(n, probabilities, size=SIMULATIONS)
    power.append([np.mean(mcnemar(many)[1] < 0.05), np.mean(unpaired_p(many) < 0.05)])
power, power_here = np.array(power[:-1]), power[-1]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[1, 1.5], layout="constrained")
rows, columns = 12, 36
waffle = np.full(rows * columns, np.nan)
waffle[:min(TEST_SIZE, len(waffle))] = examples[:len(waffle)]
colors = ["0.88", "C0", "C1", "0.5"]
top.imshow(waffle.reshape(rows, columns), cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5)
top.set_xticks(np.arange(columns + 1) - 0.5, [])
top.set_yticks(np.arange(rows + 1) - 0.5, [])
top.grid(True, color="white", lw=2)
top.tick_params(length=0)
top.spines[:].set_visible(False)
top.set_axisbelow(False)
top.set_title(f"{min(TEST_SIZE, len(waffle))} of {TEST_SIZE} test examples: only the disagreements (blue, orange) count")
top.legend(handles=[Patch(color=color, label=name) for color, name in zip(colors, OUTCOMES)],
           loc="upper center", bbox_to_anchor=(0.5, 0), ncols=4)

bottom.plot(sizes, power[:, 0], "o-", ms=4, color="C0", label="McNemar (paired)")
bottom.plot(sizes, power[:, 1], "o-", ms=4, color="C3", label="two-proportion z-test (ignores the pairing)")
bottom.axhline(0.05, color="0.5", ls="--", lw=1, label="α = 5%")
bottom.axhline(0.8, color="0.5", ls=":", lw=1.5, label="80% power")
bottom.axvline(TEST_SIZE, color="k", ls="--", lw=1.2, label=f"current n = {TEST_SIZE}")
bottom.set(title=f"how often a true gain of {100 * GAIN:.1f} points is called significant", xscale="log",
           xlabel="test-set size n", ylabel="share of significant test sets", ylim=(-0.02, 1.02))
bottom.set_xticks([50, 200, 1000, 5000, 20000], ["50", "200", "1000", "5000", "20000"])
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3)

print(f"accuracy on this test set   A {p_a:.1%}, B {p_b:.1%}")
print(f"only A right b = {b}, only B right c = {c}")
print(f"McNemar           chi² = {statistic:.2f}, p = {p_paired:.2g}")
print(f"ignoring pairing  p = {unpaired_p(counts):.2g}")
for name, se in [("paired", se_paired), ("unpaired", se_unpaired)]:
    print(f"95% CI of the gain, {name:<9} {100 * (gain - 1.96 * se):+.1f} to {100 * (gain + 1.96 * se):+.1f} points")
print(f"power at n = {TEST_SIZE}: McNemar {power_here[0]:.0%}, unpaired {power_here[1]:.0%} ({SIMULATIONS} simulated test sets)")
plt.show()
