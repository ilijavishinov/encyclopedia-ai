"""Fisher's exact test and McNemar's test for a 2x2 table.

Lists every outcome that was possible, adds up the probabilities of those at least as
unusual as the observed one, and checks how often the test raises a false alarm.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, chi2, hypergeom

# --- knobs (same as on the page) ---------------------------------------
DESIGN = "Fisher"         # "Fisher" (two separate groups) or "McNemar" (same items judged twice)
TABLE = [[4, 0], [0, 4]]  # the tea lady; for McNemar try [[30, 14], [4, 12]] (two classifiers, 60 images)
# Fisher:  rows = group 1, group 2;     columns = success, failure
# McNemar: rows = A right, A wrong;     columns = B right, B wrong


def fisher(a, row1, row2, successes):
    """All possible top-left cells given the totals, their probabilities, and the p-value."""
    cells = np.arange(max(0, successes - row2), min(row1, successes) + 1)
    probability = hypergeom.pmf(cells, row1 + row2, successes, row1)
    observed = probability[cells == a]
    return cells, probability, min(1, probability[probability <= observed * (1 + 1e-7)].sum())


def pearson_chi2(a, b, c, d):
    """Chi-square statistic of a 2x2 table (works on arrays; 0 if a total is empty)."""
    totals = (a + b) * (c + d) * (a + c) * (b + d)
    return np.where(totals > 0, (a + b + c + d) * (a * d - b * c)**2 / np.maximum(totals, 1), 0)


def mcnemar_exact(b, c):
    """Two-sided coin-flip p-value: is b out of b + c unusual for a fair coin?"""
    return np.minimum(1, 2 * binom.cdf(np.minimum(b, c), b + c, 0.5))


def fisher_error_rates(row1, row2, rates):
    """True false-alarm rate of both tests when both groups share the same success rate."""
    x, y = np.meshgrid(np.arange(row1 + 1), np.arange(row2 + 1), indexing="ij")
    exact = np.array([[fisher(i, row1, row2, i + j)[2] <= 0.05 for j in range(row2 + 1)] for i in range(row1 + 1)])
    approx = pearson_chi2(x, row1 - x, y, row2 - y) >= chi2.ppf(0.95, 1)
    chance = [binom.pmf(x, row1, r) * binom.pmf(y, row2, r) for r in rates]   # of each table
    return [c[exact].sum() for c in chance], [c[approx].sum() for c in chance]


def mcnemar_error_rates(sizes):
    exact, approx = [], []
    for m in sizes:
        b = np.arange(m + 1)
        chance = binom.pmf(b, m, 0.5)
        exact.append(chance[mcnemar_exact(b, m - b) <= 0.05].sum())
        approx.append(chance[(2 * b - m)**2 / m >= chi2.ppf(0.95, 1)].sum())
    return exact, approx


# --- compute ------------------------------------------------------------
(a, b), (c, d) = TABLE
unpaired_p = chi2.sf(pearson_chi2(a, b, c, d), 1)
if DESIGN == "Fisher":
    outcomes, probability, p = fisher(a, a + b, c + d, a + c)
    observed, extreme = a, probability <= probability[outcomes == a] * (1 + 1e-7)
    x_axis = np.linspace(0.01, 0.99, 99)
    exact, approx = fisher_error_rates(a + b, c + d, x_axis)
else:
    m = b + c
    outcomes, probability, p = np.arange(m + 1), binom.pmf(np.arange(m + 1), m, 0.5), mcnemar_exact(b, c)
    observed, extreme = b, abs(outcomes - m / 2) >= abs(b - m / 2)
    x_axis = np.arange(1, 61)
    exact, approx = mcnemar_error_rates(x_axis)

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 8.5), layout="constrained")
rows = ["group 1", "group 2"] if DESIGN == "Fisher" else ["A right", "A wrong"]
columns = ["success", "failure"] if DESIGN == "Fisher" else ["B right", "B wrong"]
counts = np.where([[DESIGN == "Fisher", True], [True, DESIGN == "Fisher"]], 1, 0.15)
top.imshow(counts, cmap="Blues", vmin=0, vmax=4, aspect="auto")
for i in range(2):
    for j in range(2):
        top.text(j, i, TABLE[i][j], ha="center", va="center", fontsize=20, weight="bold")
top.set_xticks([0, 1], columns)
top.set_yticks([0, 1], rows)
top.grid(False)
top.set_title("the table" if DESIGN == "Fisher" else "only the shaded disagreements enter McNemar's test")

middle.bar(outcomes, probability, 0.8, color=np.where(extreme, "C7", "C0"))
middle.plot(observed, probability[outcomes == observed], "ko", ms=10, mfc="none", label="your table")
middle.set(title=f"possible outcomes if there is no difference; red adds up to p = {p:.4f}", ylabel="probability",
           xlabel="top-left cell, all totals fixed" if DESIGN == "Fisher" else f"disagreements won by A, out of {b + c}")
middle.xaxis.get_major_locator().set_params(integer=True)
middle.legend()

bottom.plot(x_axis, exact, "C6", lw=2, label=f"{DESIGN} exact")
bottom.plot(x_axis, approx, "C3", lw=2, label="chi-square version")
bottom.axhline(0.05, color="0.5", ls="--", label="promised 5%")
bottom.set(title="how often the test raises a false alarm", ylabel="false alarms", ylim=0,
           xlabel="common success rate" if DESIGN == "Fisher" else "number of disagreements")
bottom.legend(ncols=3)

print(f"{DESIGN} exact test, table {TABLE}")
print(f"p-value (two-sided)        {p:.4f}")
if DESIGN == "Fisher":
    print(f"chi-square p-value         {unpaired_p:.4f}")
    print(f"P(exactly this table)      {probability[outcomes == a][0]:.4f}")
    print(f"odds ratio                 {a * d / (b * c) if b * c else np.inf:.2f}")
else:
    n = a + b + c + d
    print(f"accuracy of A and B        {(a + b) / n:.1%} and {(a + c) / n:.1%}")
    print(f"mid-p value                {1 - probability[b] / 2 if b == c else p - probability[b]:.4f}")
    print(f"chi-square version         {chi2.sf((b - c)**2 / max(b + c, 1), 1):.4f}")
    ignored = chi2.sf(pearson_chi2(a + b, c + d, a + c, b + d), 1)
    print(f"wrong: ignoring the pairs  {ignored:.4f}")
print(f"highest false-alarm rate   exact {max(exact):.1%}, chi-square {max(approx):.1%}")
plt.show()
