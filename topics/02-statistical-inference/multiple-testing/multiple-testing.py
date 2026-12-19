"""Multiple testing: Bonferroni and Benjamini-Hochberg.

Runs many tests at once, only a few of them on real effects, and compares three
rules for calling a p-value significant.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
M_TESTS = 200           # number of tests
FRACTION_REAL = 0.1     # share of tests with a real effect
EFFECT = 2.8            # size of a real effect: how far it shifts the z-score
ALPHA = 0.05
REPEATS = 2000          # repeated experiments, for the long-run error rates
SEED = 2

rng = np.random.default_rng(SEED)
real = np.arange(M_TESTS) < round(M_TESTS * FRACTION_REAL)


def run_tests():
    """Two-sided p-values of all tests: null tests have z ~ N(0, 1), real ones are shifted."""
    z = rng.normal(np.where(real, EFFECT, 0), 1)
    return 2 * norm.sf(abs(z))


def uncorrected(p):
    return p < ALPHA


def bonferroni(p):
    return p < ALPHA / len(p)


def benjamini_hochberg(p):
    """Find the largest rank i whose p-value is at most i * alpha / m, and reject everything up to it."""
    order = np.argsort(p)
    below_line = p[order] <= np.arange(1, len(p) + 1) / len(p) * ALPHA
    k = np.flatnonzero(below_line)[-1] + 1 if below_line.any() else 0
    rejected = np.zeros(len(p), bool)
    rejected[order[:k]] = True
    return rejected


RULES = {"uncorrected": uncorrected, "Bonferroni": bonferroni, "Benjamini-Hochberg": benjamini_hochberg}


def count(rejected):
    """True and false discoveries."""
    return (rejected & real).sum(), (rejected & ~real).sum()


# --- compute ------------------------------------------------------------
p = run_tests()
found = {name: count(rule(p)) for name, rule in RULES.items()}
experiments = [run_tests() for _ in range(REPEATS)]
long_run = {name: np.array([count(rule(q)) for q in experiments]) for name, rule in RULES.items()}

# --- draw ---------------------------------------------------------------
order = np.argsort(p)
rank, p_sorted, real_sorted = np.arange(1, M_TESTS + 1), p[order], real[order]
k = sum(found["Benjamini-Hochberg"])
zoom = max(5, int(np.ceil(M_TESTS / 4)))

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), width_ratios=[1.6, 1], layout="constrained")
for a in (left, right):
    a.plot(rank, rank / M_TESTS * ALPHA, "C2", lw=2, label="Benjamini–Hochberg line iα/m")
    a.axhline(ALPHA / M_TESTS, color="C3", lw=2, label="Bonferroni α/m")
    a.axhline(ALPHA, color="0.5", ls="--", lw=1.2, label="uncorrected α")
    for kind, color, label in [(True, "C0", "real effect"), (False, "C1", "no effect")]:
        a.plot(rank[real_sorted == kind], p_sorted[real_sorted == kind], "o", ms=4, color=color, label=label)
    a.set(xlabel="rank i of the sorted p-values", ylabel="p-value")
if k:
    left.vlines(k + 0.5, 0, 1.2 * ALPHA, color="C2", ls=":", label=f"BH rejects the first {k}")
left.set(title="the smallest quarter of the p-values", xlim=(0, zoom + 1))
left.set_ylim(-0.05 * ALPHA, max(2.5 * ALPHA, 1.1 * p_sorted[zoom - 1]))
left.legend(loc="upper left")
right.set(title="all p-values")

print(f"{M_TESTS} tests, {real.sum()} real effects\n")
print(f"{'':<20}{'one experiment':^22}{f'average of {REPEATS} experiments':^40}")
print(f"{'rule':<20}{'true':>8}{'false':>8}{'':>6}{'true':>8}{'false share':>14}{'any false':>12}")
for name in RULES:
    true, false = long_run[name].T
    fdr = np.mean(false / np.maximum(true + false, 1))
    print(f"{name:<20}{found[name][0]:>8}{found[name][1]:>8}{'':>6}{true.mean():>8.1f}"
          f"{fdr:>14.1%}{np.mean(false > 0):>12.1%}")
plt.show()
