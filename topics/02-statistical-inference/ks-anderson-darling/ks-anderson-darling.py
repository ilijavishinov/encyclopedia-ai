"""Kolmogorov-Smirnov and Anderson-Darling tests.

Measures the gap between two cumulative curves, once by its maximum (KS) and once
by a tail-weighted average (AD), and simulates how often each test notices a difference.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
MODE = "one sample"    # "one sample" (against the normal curve N(0,1)) or "two samples"
DIFFERENCE = "shift"   # "shift", "wider", "outliers" or "two bumps"
AMOUNT = 0.4           # 0 = no difference, 1 = large
N = 50                 # sample size (per group)
FIT_FIRST = False      # estimate mean and sd from the data first (a common mistake)
SEED = 3
STUDIES = 1500


def simulate(studies, rng):
    z = rng.normal(size=(studies, N))
    if DIFFERENCE == "shift":
        z += AMOUNT
    elif DIFFERENCE == "wider":
        z *= 1 + AMOUNT
    elif DIFFERENCE == "outliers":
        z *= np.where(rng.random(z.shape) < 0.3 * AMOUNT, 4, 1)
    else:                              # two bumps with total mean 0 and sd 1
        b = 0.97 * AMOUNT
        z = np.sqrt(1 - b**2) * z + b * rng.choice([-1, 1], z.shape)
    return np.sort(z, axis=1)


def one_sample(x):
    """KS distance D and Anderson-Darling A² of each row against N(0,1) or the fitted normal."""
    m, s = (x.mean(1, keepdims=True), x.std(1, ddof=1, keepdims=True)) if FIT_FIRST else (0, 1)
    u = np.clip(norm.cdf((x - m) / s), 1e-12, 1 - 1e-12)
    i = np.arange(1, N + 1)
    d = np.maximum(i / N - u, u - (i - 1) / N).max(1)      # just after and just before every step
    a2 = -N - ((2 * i - 1) * (np.log(u) + np.log(1 - u[:, ::-1]))).mean(1)
    return d, a2, N


def two_sample(x, y):
    both = np.concatenate([x, y], axis=1)
    from_x = both.argsort(1) < N                           # who owns each value of the joint sorting
    i = np.arange(1, 2 * N + 1)
    count_x = from_x.cumsum(1)
    d = np.abs(2 * count_x - i).max(1) / N                 # |share of x below - share of y below|
    c, i = count_x[:, :-1], i[:-1]
    a2 = ((2 * N * c - N * i)**2 / (i * (2 * N - i))).sum(1) / N**2
    return d, a2, N / 2                                    # effective sample size nm / (n + m)


def ks_p_value(d, n):
    """Kolmogorov's series, with Stephens' correction for small samples."""
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * np.asarray(d)[..., None]
    k = np.arange(1, 60)
    p = 2 * ((-1.0)**(k - 1) * np.exp(-2 * k**2 * lam**2)).sum(-1)
    return np.where(lam[..., 0] < 0.25, 1, np.clip(p, 0, 1))


def ad_p_value(a2):
    """Limiting distribution of A², approximation by Marsaglia & Marsaglia (2004)."""
    z = np.maximum(a2, 0.05)
    small = np.exp(-1.2337141 / z) / np.sqrt(z) * np.polyval(
        [0.00168691, -0.011672, 0.0347962, -0.0649821, 0.247105, 2.00012], z)
    large = np.exp(-np.exp(np.polyval([-0.0003146, 0.008056, -0.082433, 0.43424, -2.30695, 1.0776], z)))
    return 1 - np.where(z < 2, small, large)


def third_test(x, y, a2):
    """The t-test for the means; after fitting, the AD test with the table made for fitted parameters."""
    if MODE == "one sample" and FIT_FIRST:
        return a2 * (1 + 0.75 / N + 2.25 / N**2) > 0.752
    if MODE == "one sample":
        t, df = x.mean(1) / x.std(1, ddof=1) * np.sqrt(N), N - 1
    else:
        t = (x.mean(1) - y.mean(1)) / np.sqrt((x.var(1, ddof=1) + y.var(1, ddof=1)) / N)
        df = 2 * N - 2
    return 2 * t_dist.sf(np.abs(t), df) < 0.05


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x, y = simulate(1, rng), np.sort(rng.normal(size=(1, N)), axis=1)
d, a2, effective_n = one_sample(x) if MODE == "one sample" else two_sample(x, y)

xs, ys = simulate(STUDIES, rng), np.sort(rng.normal(size=(STUDIES, N)), axis=1)
ds, a2s, _ = one_sample(xs) if MODE == "one sample" else two_sample(xs, ys)
third = "AD, right table" if MODE == "one sample" and FIT_FIRST else "t-test"
rejected = {"KS": (ks_p_value(ds, effective_n) < 0.05).mean(), "AD": (ad_p_value(a2s) < 0.05).mean(),
            third: third_test(xs, ys, a2s).mean()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cdf", "cdf"], ["gap", "rates"]], figsize=(9, 7), layout="constrained")
edge = max(3.4, abs(x).max()) * 1.05
grid = np.linspace(-edge, edge, 2000)
ecdf = np.searchsorted(x[0], grid, side="right") / N
if MODE == "two samples":
    reference = np.searchsorted(y[0], grid, side="right") / N
    position = np.searchsorted(np.sort(np.r_[x[0], y[0]]), grid, side="right") / (2 * N)
else:
    m, s = (x.mean(), x.std(ddof=1)) if FIT_FIRST else (0, 1)
    position = reference = norm.cdf(grid, m, s)
gap = np.abs(ecdf - reference)
worst = gap.argmax()
ax["cdf"].plot(grid, reference, "C1", lw=2, label="second sample" if MODE == "two samples" else "reference")
ax["cdf"].plot(grid, ecdf, "C0", lw=2, label="your data (empirical CDF)")
ax["cdf"].vlines(grid[worst], *sorted([ecdf[worst], reference[worst]]), color="C7", lw=4, label=f"D = {d[0]:.3f}")
ax["cdf"].set(title=f"{MODE}, {DIFFERENCE} {AMOUNT}", xlabel="x", ylabel="share of data ≤ x")
ax["cdf"].legend(loc="upper left")

inside = (position > 0.004) & (position < 0.996)
q, raw = position[inside], np.sqrt(effective_n) * gap[inside]
ax["gap"].plot(q, raw / np.sqrt(q * (1 - q)), "C6", label="tail-weighted (AD)")
ax["gap"].fill_between(q, raw, color="C7", alpha=0.2)
ax["gap"].plot(q, raw, "C7", label="raw gap (KS)")
ax["gap"].axhline(1.358, color="0.5", ls="--", lw=1, label="KS 5% limit")
ax["gap"].set(title="where the gap is", xlabel="position in the distribution", ylabel="gap × √n")
ax["gap"].legend()

bars = ax["rates"].bar(list(rejected), list(rejected.values()), 0.55, color=["C7", "C6", "C3"])
ax["rates"].bar_label(bars, fmt="{:.1%}")
ax["rates"].axhline(0.05, color="k", ls="--", lw=1)
ax["rates"].set(title=f"studies rejected at 5% ({'power' if AMOUNT else 'false alarms'})", ylim=(0, 1.08))

print(f"KS  D  = {d[0]:.3f}   p = {ks_p_value(d, effective_n)[0]:.4f}")
print(f"AD  A² = {a2[0]:.2f}    p = {ad_p_value(a2)[0]:.4f}")
print("rejected at 5%: " + ", ".join(f"{name} {share:.1%}" for name, share in rejected.items()))
plt.show()
