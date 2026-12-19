"""Effect sizes for two averages, two percentages and several groups.

Computes Cohen's d, risk and odds ratios, and eta- and omega-squared from their
definitions, and shows what each of them does and does not depend on.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_dist, norm, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
D = 0.5                      # two averages: Cohen's d
PEOPLE = 20                  # per group, for Hedges' correction
RATE_CONTROL = 0.20          # two percentages; aspirin trial: 189 / 11034
RATE_TREATED = 0.10          #                                 104 / 11037
DISTANCE = 0.5               # four groups: distance between neighbouring group means (sd units)
GROUP_SIZE = 10
SEED = 4
STUDIES = 4000


def p_value_for_d(d, n):
    """p-value of the t-test if this d is observed with n people per group."""
    return 2 * t_dist.sf(abs(d) * np.sqrt(n / 2), 2 * n - 2)


def standard_error_of_d(d, n):
    return np.sqrt(2 / n + d**2 / (4 * n))


def explained_variance(x):
    """eta², omega² and F for data of shape (..., groups, people)."""
    k, n = x.shape[-2:]
    means = x.mean(-1)
    between = n * ((means - means.mean(-1, keepdims=True))**2).sum(-1)
    within = ((x - means[..., None])**2).sum((-2, -1))
    ms_within = within / (k * (n - 1))
    total = between + within
    eta2 = between / total
    omega2 = (between - (k - 1) * ms_within) / (total + ms_within)   # minus what chance alone produces
    return eta2, omega2, between / (k - 1) / ms_within


# --- compute ------------------------------------------------------------
overlap = 2 * norm.cdf(-abs(D) / 2)
superiority = norm.cdf(D / np.sqrt(2))
hedges_g = D * (1 - 3 / (4 * (2 * PEOPLE - 2) - 1))

p0, p1 = RATE_CONTROL, RATE_TREATED
risk_ratio = p1 / p0
odds_ratio = (p1 / (1 - p1)) / (p0 / (1 - p0))
risk_difference = p1 - p0

rng = np.random.default_rng(SEED)
group_means = DISTANCE * (np.arange(4) - 1.5)[:, None]
x = group_means + rng.normal(size=(4, GROUP_SIZE))
eta2, omega2, F = explained_variance(x)
true_share = group_means.var() / (group_means.var() + 1)
sizes = np.array([3, 4, 5, 7, 10, 15, 20, 30, 45, 60])
averages = np.array([[v.mean() for v in explained_variance(group_means + rng.normal(size=(STUDIES, 4, n)))[:2]]
                     for n in sizes])

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
(curves, rates, groups), (intervals, carried, bias) = axes
grid = np.linspace(-3.5, D + 3.5, 400)
curves.plot(grid, norm.pdf(grid), "C1", lw=2, label="group A")
curves.plot(grid, norm.pdf(grid, D), "C0", lw=2, label="group B")
curves.fill_between(grid, np.minimum(norm.pdf(grid), norm.pdf(grid, D)), color="0.8", label=f"overlap {overlap:.0%}")
curves.set(title=f"two averages: d = {D}", xlabel="measurement (sd units)", yticks=[], ylim=(0, 0.52))
curves.legend(loc="upper left", ncols=3, columnspacing=1)

for row, n in enumerate([1000, 300, 100, 30, 10]):
    intervals.errorbar(D, row, xerr=1.96 * standard_error_of_d(D, n), fmt="o", color="C0", lw=2.5)
    intervals.text(D + 1.5, row, f"p = {p_value_for_d(D, n):.2g}", va="center", ha="right")
intervals.axvline(0, color="k", lw=1)
intervals.set_yticks(range(5), ["n = 1000", "300", "100", "30", "10"])
intervals.set(title="more people: same d, other p", xlabel="d with its 95% interval", xlim=(D - 1.1, D + 1.6))

bars = rates.bar(["comparison", "treated"], [p0, p1], 0.6, color=["C1", "C0"])
rates.bar_label(bars, fmt="{:.2%}")
rates.set(title=f"two percentages: RR {risk_ratio:.2f}, OR {odds_ratio:.2f}", ylabel="rate", ylim=(0, 1.15 * max(p0, p1)))
base = np.linspace(0, 1, 300)
for treated, color, label in [(odds_ratio * base / (1 - base + odds_ratio * base), "C6", "same odds ratio"),
                              (risk_ratio * base, "C3", "same relative risk"),
                              (base + risk_difference, "C2", "same difference")]:
    carried.plot(base, np.where((treated >= 0) & (treated <= 1), treated, np.nan), color, lw=2, label=label)
carried.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
carried.plot(p0, p1, "ko", ms=8)
carried.set(title="“the same effect” at other base rates", xlabel="rate, comparison group", ylabel="rate, treated group")
carried.legend()

for g in range(4):
    color = ["C1", "C0", "C2", "C6"][g]
    groups.scatter(g + rng.uniform(-0.15, 0.15, GROUP_SIZE), x[g], color=color, s=18, alpha=0.8)
    groups.plot([g - 0.3, g + 0.3], [x[g].mean()] * 2, "k", lw=3)
groups.axhline(x.mean(), color="0.6", ls="--", lw=1)
groups.set(title=f"four groups: η² = {eta2:.0%}, ω² = {omega2:.0%}", xticks=range(4), xlabel="group")
bias.plot(sizes, averages[:, 0], "C3o-", label="average η²")
bias.plot(sizes, averages[:, 1], "C2o-", label="average ω²")
bias.axhline(true_share, color="k", ls="--", lw=1, label="true share")
bias.set(title="η² is too high in small samples", xscale="log", xlabel="people per group", ylabel="explained share", ylim=0)
bias.set_xticks([3, 5, 10, 20, 60], [3, 5, 10, 20, 60])
bias.minorticks_off()
bias.legend()

print(f"d = {D}: overlap {overlap:.1%}, P(random B > random A) = {superiority:.1%}, Hedges' g = {hedges_g:.3f}")
print(f"rates {p0:.2%} and {p1:.2%}: difference {100 * risk_difference:+.2f} points, relative risk {risk_ratio:.2f}, "
      f"odds ratio {odds_ratio:.2f}")
print(f"number needed to treat: {1 / abs(risk_difference) if risk_difference else np.inf:.1f}")
p = f_dist.sf(F, 3, 4 * GROUP_SIZE - 4)
print(f"four groups: eta² {eta2:.1%}, omega² {omega2:.1%}, true share {true_share:.1%}, F = {F:.2f}, p = {p:.4f}")
print("average eta² / omega² with 5 per group: {:.1%} / {:.1%}".format(*averages[2]))
plt.show()
