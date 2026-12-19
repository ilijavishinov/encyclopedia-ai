"""Benford's law: why so many numbers start with a 1.

Generates numbers from several sources, shows them on a log scale with the bands that start with a chosen
digit, and compares the shares of first digits with Benford's law.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
SOURCE = "invoices"      # invoices, product, powers of 2, fibonacci, uniform, heights
N = 1000
SPREAD = 0.7             # invoices: SD of log10(amount), i.e. measured in powers of ten (0.05 to 1.5)
FACTORS = 5              # product: how many random factors are multiplied
UNITS = 1.0              # multiply everything by this (a change of units, 1 to 10)
SPLIT = 0.0              # share of invoices split to stay just below a 5,000 limit (0 to 0.3)
DIGIT = 1                # digit to highlight
SEED = 1

rng = np.random.default_rng(SEED)
GOLDEN = (1 + np.sqrt(5)) / 2


def invoices():
    split = rng.random(N) < SPLIT
    return np.where(split, np.log10(rng.uniform(4500, 4999, N)), rng.normal(2.8, SPREAD, N))


def fibonacci():
    k = np.arange(1, N + 1)
    log = k * np.log10(GOLDEN) - np.log10(np.sqrt(5))        # Binet's formula, exact enough for large k
    log[:40] = np.log10(np.round(10 ** log[:40]))            # the first ones need rounding
    return log


# Every source returns log10 of its numbers: the first digit needs nothing else, and 2**1000 stays harmless.
SOURCES = {
    "invoices": invoices,
    "product": lambda: np.log10(10 * (1 - rng.random((N, FACTORS)))).sum(axis=1),
    "powers of 2": lambda: np.arange(1, N + 1) * np.log10(2),
    "fibonacci": fibonacci,
    "uniform": lambda: np.log10(1000 * (1 - rng.random(N))),
    "heights": lambda: np.log10(rng.normal(170, 10, N)),
}


def first_digit(log):
    """The fractional part of the logarithm decides: [0, 0.301) is a 1, [0.301, 0.477) is a 2, ..."""
    return np.minimum(9, np.floor(10 ** (log % 1) + 1e-9)).astype(int)


# --- compute ------------------------------------------------------------
log = SOURCES[SOURCE]() + np.log10(UNITS)
digits = np.arange(1, 10)
benford = np.log10(1 + 1 / digits)
observed = np.bincount(first_digit(log), minlength=10)[1:] / N
chi2 = N * np.sum((observed - benford)**2 / benford)
p_value = stats.chi2.sf(chi2, df=8)

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 7.5), layout="constrained")
low = np.floor(log.min() + 1e-9)
high = max(low + 1, np.ceil(log.max()))
if high - low > 8:                                           # show at most eight powers of ten
    low = max(low, np.round(log.mean()) - 4 if SOURCE in ("invoices", "product") else low)
    high = low + 8
decades = np.arange(low, high)
bins = len(decades) * max(12, 100 // len(decades))
a.hist(log[(log >= low) & (log < high)], np.linspace(low, high, bins + 1), zorder=2)
for k in decades:
    a.axvspan(k + np.log10(DIGIT), k + np.log10(DIGIT + 1), color="C3", alpha=0.3, lw=0, zorder=1,
              label=f"starts with {DIGIT}" if k == low else None)
    a.axvline(k, color="0.5", lw=1)
a.set_xticks(np.arange(low, high + 1), [f"$10^{{{k:.0f}}}$" for k in np.arange(low, high + 1)])
a.grid(False)
a.set(title=f"{N:,} numbers: {SOURCE}", xlabel="value (log scale)", ylabel="count", xlim=(low, high))
a.legend(loc="upper left")

b.bar(digits, observed, 0.7, color=["C3" if d == DIGIT else "C0" for d in digits], label="observed")
noise = 1.96 * np.sqrt(benford * (1 - benford) / N)
b.errorbar(digits, benford, noise, color="C1", ecolor="k", marker="o",
           label="Benford's law ± 95% sampling range")
b.set(xlabel="first digit", ylabel="share", xticks=digits)
b.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
b.legend()

print(f"{'digit':<10}" + "".join(f"{d:>6}" for d in digits))
print(f"{'observed %':<10}" + "".join(f"{100 * v:>6.1f}" for v in observed))
print(f"{'Benford %':<10}" + "".join(f"{100 * v:>6.1f}" for v in benford))
print(f"chi-square {chi2:.1f} with 8 degrees of freedom, p-value {p_value:.3g}")
print(f"average gap {100 * np.mean(abs(observed - benford)):.2f} points")
plt.show()
