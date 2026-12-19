"""Normality tests: Shapiro-Wilk, Jarque-Bera and Anderson-Darling.

Tests one sample for normality, then compares how often the tests object with how much
the non-normal shape really harms a t-test at the same sample size.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "exponential"  # any key of SHAPES
N = 20                 # size of the sample in the upper plots
SEED = 2
SIZES = [10, 20, 40, 80, 160, 320, 640]
TEST_STUDIES, T_STUDIES = 1000, 6000   # simulated samples per size

SHAPES = {             # name: (generator, true mean)
    "normal": (lambda rng, size: rng.normal(size=size), 0),
    "exponential": (lambda rng, size: rng.exponential(size=size), 1),
    "mildly skewed": (lambda rng, size: rng.gamma(8, size=size), 8),
    "heavy tails": (lambda rng, size: rng.standard_t(4, size), 0),
    "uniform": (lambda rng, size: rng.random(size), 0.5),
    "two bumps": (lambda rng, size: rng.choice([-2, 2], size) + rng.normal(size=size), 0),
}


def normal_quantiles(n):
    """Roughly where the sorted values of a standard normal sample of size n are expected."""
    return norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))


def shapiro_wilk(x):
    """W and p-value for each row of sorted x (Royston's 1995 approximation, 6 ≤ n ≤ 5000)."""
    n = x.shape[1]
    m = normal_quantiles(n)
    u = 1 / np.sqrt(n)
    a = m / np.sqrt(m @ m)
    # the two largest weights get a polynomial correction, the others are rescaled to unit length
    last = a[-1] + np.polyval([-2.706056, 4.434685, -2.07119, -0.147981, 0.221157, 0], u)
    second = a[-2] + np.polyval([-3.582633, 5.682633, -1.752461, -0.293762, 0.042981, 0], u)
    a = m * np.sqrt((1 - 2 * last**2 - 2 * second**2) / (m @ m - 2 * m[-1]**2 - 2 * m[-2]**2))
    a[[0, 1, -2, -1]] = -last, -second, second, last
    w = (x @ a)**2 / ((x - x.mean(1, keepdims=True))**2).sum(1)
    # a transformation of W that is close to normal under the null
    if n <= 11:
        y = -np.log(0.459 * n - 2.273 - np.log(1 - w))
        mean = np.polyval([-0.0006714, 0.025054, -0.39978, 0.544], n)
        sd = np.exp(np.polyval([-0.0020322, 0.062767, -0.77857, 1.3822], n))
    else:
        y, k = np.log(1 - w), np.log(n)
        mean = np.polyval([0.0038915, -0.083751, -0.31082, -1.5861], k)
        sd = np.exp(np.polyval([0.0030302, -0.082676, -0.4803], k))
    return w, norm.sf((y - mean) / sd)


def jarque_bera(x):
    """Skewness, excess kurtosis, JB and its p-value (chi-square with 2 df: exp(-JB/2))."""
    z = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    skew, kurtosis = (z**3).mean(1), (z**4).mean(1) - 3
    jb = x.shape[1] * (skew**2 / 6 + kurtosis**2 / 24)
    return skew, kurtosis, jb, np.exp(-jb / 2)


def anderson_darling_rejects(x):
    """A² against the fitted normal; 0.752 is the 5% limit when mean and sd are estimated."""
    n = x.shape[1]
    z = (x - x.mean(1, keepdims=True)) / x.std(1, ddof=1, keepdims=True)
    i = np.arange(1, n + 1)
    a2 = -n - ((2 * i - 1) * (norm.logcdf(z) + norm.logsf(z[:, ::-1]))).mean(1)
    return a2 * (1 + 0.75 / n + 2.25 / n**2) > 0.752


# --- compute ------------------------------------------------------------
draw, true_mean = SHAPES[SHAPE]
x = np.sort(draw(np.random.default_rng(SEED), (1, N)))
w, p_w = shapiro_wilk(x)
skew, kurtosis, jb, p_jb = jarque_bera(x)

rng = np.random.default_rng(SEED + 1)
curves = {"Shapiro–Wilk": [], "Anderson–Darling": [], "Jarque–Bera": [], "false alarms of a t-test": []}
for n in SIZES:
    s = np.sort(draw(rng, (TEST_STUDIES, n)))
    rejected = [shapiro_wilk(s)[1] < 0.05, anderson_darling_rejects(s), jarque_bera(s)[3] < 0.05]
    s = draw(rng, (T_STUDIES, n))       # t-test of the true mean, so every rejection is an error
    t = (s.mean(1) - true_mean) / s.std(1, ddof=1) * np.sqrt(n)
    rejected.append(np.abs(t) > t_dist.ppf(0.975, n - 1))
    for curve, r in zip(curves.values(), rejected):
        curve.append(r.mean())

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["qq", "hist"], ["rates", "rates"]], figsize=(9, 7.5), layout="constrained")
q = normal_quantiles(N)
ax["qq"].plot(q, q, "C1", lw=2)
ax["qq"].plot(q, (x[0] - x.mean()) / x.std(ddof=1), "C0o")
ax["qq"].set(title=f"Q–Q plot, W = {w[0]:.3f}", xlabel="expected normal quantile", ylabel="data, standardized")
ax["hist"].hist(x[0], bins=int(5 + np.sqrt(N)), density=True, color="C0", edgecolor="white")
edge = np.linspace(x.mean() - 3 * x.std(), x.mean() + 3 * x.std(), 200)
ax["hist"].plot(edge, norm.pdf(edge, x.mean(), x.std(ddof=1)), "C1", lw=2)
ax["hist"].set(title=f"{SHAPE} data with the fitted normal", xlabel="x")
for (name, curve), color in zip(curves.items(), ["C0", "C3", "C2", "C7"]):
    ax["rates"].plot(SIZES, curve, "o-", color=color, lw=3 if "t-test" in name else 2, label=name)
ax["rates"].axhline(0.05, color="0.5", ls="--", lw=1)
ax["rates"].axvline(N, color="0.5", ls=":", lw=1)
ax["rates"].set(title="sharp-eyed where it no longer matters", xscale="log", xlabel="sample size n",
                ylabel="share of samples rejected", ylim=(0, 1.03))
ax["rates"].set_xticks(SIZES, SIZES)
ax["rates"].minorticks_off()
ax["rates"].legend(loc="center right")

print(f"{SHAPE}, n = {N}")
print(f"Shapiro-Wilk  W = {w[0]:.3f}, p = {p_w[0]:.4f}")
print(f"skewness {skew[0]:.2f}, excess kurtosis {kurtosis[0]:.2f}")
print(f"Jarque-Bera   JB = {jb[0]:.2f}, p = {p_jb[0]:.4f}")
print("rejected at n =    " + "".join(f"{n:>7}" for n in SIZES))
for name, curve in curves.items():
    print(f"{name.replace('false alarms of a ', ''):<19}" + "".join(f"{c:>7.1%}" for c in curve))
plt.show()
