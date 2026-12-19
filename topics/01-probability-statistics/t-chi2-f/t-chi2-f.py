"""Student t, chi-square & F: how statistics of small normal samples bounce around.

Draws many small samples from a standard normal, computes one statistic per sample and
compares its histogram with the exact density and its cut-off value.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import betaln, gammaln

# --- knobs (same as on the page) ---------------------------------------
STATISTIC = "t"      # t (mean / its standard error), chi2 (scaled variance), F (variance ratio)
N = 3                # sample size
N2 = 10              # size of the second sample (F only)
SHOW_NORMAL = True   # overlay the standard normal (t only)
SAMPLES = 6000
SEED = 8


def t_pdf(x, v):
    """Normal divided by a noisy estimate of its own scale: a power law instead of exp(-x²/2)."""
    constant = gammaln((v + 1) / 2) - gammaln(v / 2) - 0.5 * np.log(v * np.pi)
    return np.exp(constant - (v + 1) / 2 * np.log1p(x**2 / v))


def chi2_pdf(x, k):
    """Sum of k squared standard normals."""
    return np.exp((k / 2 - 1) * np.log(x) - x / 2 - gammaln(k / 2) - k / 2 * np.log(2))


def f_pdf(x, d1, d2):
    """Ratio of two independent chi-squares, each divided by its degrees of freedom."""
    powers = d1 * np.log(d1 * x) + d2 * np.log(d2) - (d1 + d2) * np.log(d1 * x + d2)
    return np.exp(powers / 2 - np.log(x) - betaln(d1 / 2, d2 / 2))


# --- simulate -----------------------------------------------------------
rng = np.random.default_rng(SEED)
x = rng.normal(size=(SAMPLES, N))              # one sample per row; the true mean is 0 and variance 1
y = rng.normal(size=(SAMPLES, N2))
mean, variance = x.mean(axis=1), x.var(axis=1, ddof=1)
d1, d2 = N - 1, N2 - 1                         # degrees of freedom

if STATISTIC == "t":
    values = mean / np.sqrt(variance / N)
    cutoff = stats.t.ppf(0.975, d1)
    left, right = -6, 6
    pdf, name = lambda v: t_pdf(v, d1), f"Student t (ν = {d1})"
    marks, mark_name = [-cutoff, cutoff], f"±t(0.975) = ±{cutoff:.2f}"
elif STATISTIC == "chi2":
    values = (N - 1) * variance
    left, right = 0, d1 + 5 * np.sqrt(2 * d1) + 3
    pdf, name = lambda v: chi2_pdf(v, d1), f"chi-square (k = {d1})"
    marks, mark_name = [d1], f"mean = {d1} (where s² = σ²)"
else:
    values = variance / y.var(axis=1, ddof=1)
    cutoff = stats.f.ppf(0.95, d1, d2)
    left, right = 0, max(4, stats.f.ppf(0.985, d1, d2))
    pdf, name = lambda v: f_pdf(v, d1, d2), f"F({d1}, {d2})"
    marks, mark_name = [cutoff], f"95% point = {cutoff:.2f}"

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[1, 2.6], layout="constrained")
groups = [(x[-1], "C0", "sample 1")] + [(y[-1], "C1", "sample 2")] * (STATISTIC == "F")
for row, (data, color, label) in enumerate(groups):
    top.errorbar(data.mean(), -row, xerr=data.std(ddof=1), color=color, alpha=0.5, lw=3)
    top.plot(data, np.full(len(data), -row), "o", color=color)
    top.plot(data.mean(), -row, "k|", ms=22, mew=2.5)
top.axvline(0, color="C7", ls="--", lw=1.2)
top.set_yticks([-i for i in range(len(groups))], [g[2] for g in groups])
top.set(title=f"last draw: statistic = {values[-1]:.3f}  (tall tick = sample mean, bar = ±1 sample sd)",
        xlim=(-3.5, 3.5), ylim=(-len(groups) + 0.3, 0.7), xlabel="value (dashed: the true mean)")

bins = 60
weights = np.full(SAMPLES, bins / (right - left) / SAMPLES)       # density, counting values outside the plot
heights, _, _ = ax.hist(values, bins, (left, right), weights=weights, color="C0", alpha=0.4,
                        label=f"{SAMPLES} samples")
v = np.linspace(left + 1e-3, right, 600)
ax.plot(v, pdf(v), "C0", lw=2.5, label=name)
highest = max(pdf(v).max(), heights.max())
if STATISTIC == "t":
    highest = max(highest, 0.4)
    for a, b in [(left, -1.96), (1.96, right)]:
        ax.axvspan(a, b, color="C3", alpha=0.1, label="beyond ±1.96" if a == left else None)
    if SHOW_NORMAL:
        ax.plot(v, stats.norm.pdf(v), "k--", lw=1.5, label="standard normal")
elif d1 <= 2:
    highest = min(highest, 2.2)                                   # this density shoots up at zero
for i, mark in enumerate(marks):
    ax.axvline(mark, color="C7", lw=1.4, label=mark_name if i == 0 else None)
ax.set(xlim=(left, right), ylim=(0, 1.15 * highest), xlabel=STATISTIC, ylabel="density")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=5)

print(f"{name}, {SAMPLES} samples")
if STATISTIC == "t":
    share = (abs(values) > 1.96).mean()
    print(f"share with |t| > 1.96   exact {2 * stats.t.sf(1.96, d1):.1%}, simulated {share:.1%}")
    print(f"correct cut-off t0.975  {cutoff:.3f} instead of 1.96")
    theory = f"{np.sqrt(d1 / (d1 - 2)):.3f}" if d1 > 2 else "infinite"
    print(f"sd of t                 theory {theory}, simulated {values.std(ddof=1):.3f}")
elif STATISTIC == "chi2":
    print(f"mean                    theory {d1}, simulated {values.mean():.3f}")
    share = (values < d1).mean()
    print(f"share with s² < σ²      exact {stats.chi2.cdf(d1, d1):.1%}, simulated {share:.1%}")
    low, high = stats.chi2.ppf([0.025, 0.975], d1) / d1
    print(f"95% range of s² / σ²    {low:.2f} to {high:.2f}")
else:
    print(f"95% point F0.95         {cutoff:.3f}")
    print(f"share above it          nominal 5%, simulated {(values > cutoff).mean():.1%}")
    print(f"share with ratio > 2    exact {stats.f.sf(2, d1, d2):.1%}, simulated {(values > 2).mean():.1%}")
plt.show()
