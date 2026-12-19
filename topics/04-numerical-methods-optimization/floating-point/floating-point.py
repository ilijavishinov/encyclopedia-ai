"""Floating point: what a computer's numbers can and cannot represent.

Simulates small number formats by rounding after every operation, then shows the
gaps between numbers, three ways to add a long list, and catastrophic cancellation.
"""
import math

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FORMAT = "bfloat16"  # any key of FORMATS
LOG10_X = -1.0       # the value to store is x = 10 ** LOG10_X
TERMS = 100_000      # length of the summation experiment
SEED = 7

FORMATS = {          # name: (exponent bits, mantissa bits, largest finite value)
    "FP32": (8, 23, (2 - 2**-23) * 2.0**127),
    "bfloat16": (8, 7, (2 - 2**-7) * 2.0**127),
    "FP16": (5, 10, 65504.0),
    "FP8 E5M2": (5, 2, 57344.0),
    "FP8 E4M3": (4, 3, 448.0),
    "FP4 E2M1": (2, 1, 6.0),
}
E_BITS, M_BITS, LARGEST = FORMATS[FORMAT]
BIAS = 2 ** (E_BITS - 1) - 1
E_MIN = 1 - BIAS     # exponent of the smallest normal number; below it the gaps stop shrinking
EPS = 2.0**-M_BITS   # machine epsilon: the gap just above 1


def gap(x):
    """Distance between neighbouring numbers of the format around x."""
    exponent = math.frexp(abs(x))[1] - 1
    return 2.0 ** (max(exponent, E_MIN) - M_BITS)


def fl(x):
    """Round to the nearest number of the format (round() sends ties to even, like IEEE 754)."""
    if x == 0 or not math.isfinite(x):
        return x
    r = round(x / gap(x)) * gap(x)
    return r if abs(r) <= LARGEST else math.copysign(math.inf, x)


def bits(r):
    """Sign, exponent field and mantissa field of a number that the format can represent."""
    if math.isinf(r):
        return "overflow"
    exponent = max(math.frexp(r)[1] - 1, E_MIN) if r else E_MIN
    whole = round(r / gap(r)) if r else 0          # mantissa with its leading 1, as an integer
    field = exponent + BIAS if whole >= 2**M_BITS else 0
    return f"0 {field:0{E_BITS}b} {whole % 2**M_BITS:0{M_BITS}b}"


def naive_sums(x):
    s = 0.0
    for v in x:
        s = fl(s + v)
        yield s


def kahan_sums(x):
    s = lost = 0.0
    for v in x:
        y = fl(v - lost)               # put back what the previous addition lost
        t = fl(s + y)
        lost = fl(fl(t - s) - y)       # what t really gained, minus what it should have gained
        s = t
        yield s


def pairwise_sum(x):
    if len(x) <= 8:
        return list(naive_sums(x))[-1]
    half = len(x) // 2
    return fl(pairwise_sum(x[:half]) + pairwise_sum(x[half:]))


def divide(a, b):
    return fl(a / b) if b else math.nan


def one_minus_cos(x):                  # (1 - cos x) / x^2, as written
    return divide(fl(1 - fl(math.cos(x))), fl(fl(x) * fl(x)))


def two_sin_squared(x):                # the same number without the subtraction: 2 sin^2(x/2) / x^2
    s = fl(math.sin(fl(x / 2)))
    return divide(fl(2 * fl(s * s)), fl(fl(x) * fl(x)))


# --- compute ------------------------------------------------------------
x = 10**LOG10_X
smallest = 2.0 ** (E_MIN - M_BITS)     # smallest positive (subnormal) number
magnitudes = np.logspace(math.log10(smallest) - 0.3, math.log10(LARGEST), 900)

terms = [fl(v) for v in np.random.default_rng(SEED).uniform(size=TERMS)]
exact = np.cumsum(terms)               # float64 is precise enough to serve as the truth here
counts = np.unique(np.round(np.logspace(1, math.log10(TERMS), 41)).astype(int))
sums = {"naive running sum": np.array(list(naive_sums(terms)))[counts - 1],
        "pairwise (tree)": np.array([pairwise_sum(terms[:n]) for n in counts]),
        "Kahan compensated": np.array(list(kahan_sums(terms)))[counts - 1]}
sum_errors = {name: abs(s - exact[counts - 1]) / exact[counts - 1] for name, s in sums.items()}

angles = np.logspace(-4, 0, 400)
truth = 2 * np.sin(angles / 2) ** 2 / angles**2
cancel_errors = {name: abs(np.array([f(a) for a in angles]) - truth) / truth
                 for name, f in [("naive $(1-\\cos x)/x^2$", one_minus_cos),
                                 ("stable $2\\sin^2(x/2)/x^2$", two_sin_squared)]}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["gap", "gap"], ["sum", "cancel"]], figsize=(9.5, 7.5), layout="constrained")
ax["gap"].loglog(magnitudes, [gap(v) / v for v in magnitudes], label="gap to the next number ÷ |x|")
ax["gap"].axhline(EPS, color="0.5", ls="--", lw=1, label=f"machine $\\varepsilon = 2^{{-{M_BITS}}}$")
ax["gap"].axvspan(magnitudes[0], 2.0**E_MIN, color="0.5", alpha=0.15, lw=0, label="subnormal")
ax["gap"].axvspan(LARGEST, LARGEST * 4, color="C3", alpha=0.3, lw=0, label="overflow")
ax["gap"].axvline(x, color="k", ls=":", label=f"your x = {x:.4g}")
ax["gap"].set(title=f"{FORMAT}: 1 + {E_BITS} + {M_BITS} bits", xlabel="|x|", ylabel="relative gap",
              xlim=(min(magnitudes[0], x / 2), max(LARGEST * 4, x * 2)), ylim=(EPS / 30, 2))
ax["gap"].legend(loc="lower center", ncols=5, frameon=True, framealpha=1, edgecolor="none")

for key, xs, errors, colors in [("sum", counts, sum_errors, ["C3", "C2", "C0"]),
                                ("cancel", angles, cancel_errors, ["C3", "C0"])]:
    for (name, e), color in zip(errors.items(), colors):
        ax[key].loglog(xs, np.maximum(e, 10**-8.4), color=color, label=name)
    ax[key].axhline(EPS / 2, color="0.5", ls="--", lw=1, label="unit roundoff u")
    ax[key].set(ylabel="relative error", ylim=(10**-8.5, 100))
    ax[key].legend(loc="upper left", ncols=2)
ax["sum"].set(title="adding n uniform(0, 1) numbers", xlabel="number of terms n")
ax["cancel"].set(title="cancellation: two formulas for one value", xlabel="x")

stored = fl(x)
print(f"{FORMAT}: machine eps {EPS:.2e}, about {M_BITS * math.log10(2) + 0.3:.1f} decimal digits")
print(f"largest {LARGEST:.4g}, smallest normal {2.0**E_MIN:.2e}, smallest subnormal {smallest:.2e}")
print(f"x = {x:.8g} is stored as {stored:.10g}   relative error {abs(stored - x) / x:.2e}")
print(f"bits (sign, exponent, mantissa): {bits(stored)}")
print(f"relative error of the sum of {TERMS} terms:")
for name, e in sum_errors.items():
    print(f"  {name:<18} {e[-1]:.1e}   (computed {sums[name][-1]:.1f}, exact {exact[-1]:.1f})")
t = 10**-1.5
print(f"(1 - cos x)/x^2 at x = {t:.3f}: naive {one_minus_cos(t):.5f}, stable {two_sin_squared(t):.5f}, "
      "exact 0.49996")
plt.show()
