"""The distribution zoo: nine continuous distributions, each with its own story.

Draws the density and the CDF of one distribution next to a normal with the same
mean and variance, and a gallery of all nine with their current parameters.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betainc, gammainc, gammaln, ndtr, stdtr

# --- knobs (same as on the page) ---------------------------------------
DISTRIBUTION = "gamma"    # any key of ZOO below
UNIFORM = (0.0, 2.0)      # lower end a, width b - a
EXPONENTIAL = (1.0,)      # rate lambda
GAMMA = (2.0, 1.0)        # shape k, scale theta
BETA = (2.0, 5.0)         # alpha, beta
STUDENT_T = (3,)          # degrees of freedom nu
CHI2 = (4,)               # degrees of freedom k
LOGNORMAL = (0.0, 0.6)    # mean and sd of log X
LAPLACE = (0.0, 1.0)      # location, scale b
CAUCHY = (0.0, 1.0)       # location, scale gamma
SHOW_NORMAL = True        # overlay a normal with the same mean and variance


def positive(formula):
    """A function that is 0 for x <= 0 (the formula is never evaluated there)."""
    return lambda x, *p: np.where(x > 0, formula(np.where(x > 0, x, 1.0), *p), 0.0)


def beta_pdf(x, a, b):
    inside = (x > 0) & (x < 1)
    u = np.where(inside, x, 0.5)
    log_f = (a - 1) * np.log(u) + (b - 1) * np.log(1 - u) - (gammaln(a) + gammaln(b) - gammaln(a + b))
    return np.where(inside, np.exp(log_f), 0.0)


def t_pdf(x, nu):
    constant = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
    return np.exp(constant - (nu + 1) / 2 * np.log(1 + x**2 / nu))


def normal_pdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


gamma_pdf = positive(lambda x, k, th: np.exp((k - 1) * np.log(x) - x / th - gammaln(k) - k * np.log(th)))
gamma_cdf = positive(lambda x, k, th: gammainc(k, x / th))
nan, inf = float("nan"), float("inf")

# name: (parameters, density, CDF, (mean, variance), plot range)
ZOO = {
    "uniform": (UNIFORM, lambda x, a, w: ((x >= a) & (x <= a + w)) / w,
                lambda x, a, w: np.clip((x - a) / w, 0, 1),
                lambda a, w: (a + w / 2, w**2 / 12), lambda a, w: (a - 1, a + w + 1)),
    "exponential": (EXPONENTIAL, positive(lambda x, rate: rate * np.exp(-rate * x)),
                    positive(lambda x, rate: 1 - np.exp(-rate * x)),
                    lambda rate: (1 / rate, 1 / rate**2), lambda rate: (-0.2 / rate, 6 / rate)),
    "gamma": (GAMMA, gamma_pdf, gamma_cdf,
              lambda k, th: (k * th, k * th**2), lambda k, th: (-0.1, (k + 6 * k**0.5) * th + 1)),
    "beta": (BETA, beta_pdf, lambda x, a, b: betainc(a, b, np.clip(x, 0, 1)),
             lambda a, b: (a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))), lambda a, b: (-0.05, 1.05)),
    "student t": (STUDENT_T, t_pdf, lambda x, nu: stdtr(nu, x),
                  lambda nu: (0.0 if nu > 1 else nan, nu / (nu - 2) if nu > 2 else inf), lambda nu: (-6, 6)),
    "chi2": (CHI2, lambda x, k: gamma_pdf(x, k / 2, 2), lambda x, k: gamma_cdf(x, k / 2, 2),
             lambda k: (k, 2 * k), lambda k: (-0.2, k + 5 * (2 * k) ** 0.5 + 2)),
    "lognormal": (LOGNORMAL, positive(lambda x, m, s: normal_pdf(np.log(x), m, s) / x),
                  positive(lambda x, m, s: ndtr((np.log(x) - m) / s)),
                  lambda m, s: (np.exp(m + s**2 / 2), (np.exp(s**2) - 1) * np.exp(2 * m + s**2)),
                  lambda m, s: (-0.1, np.exp(m + 3 * s))),
    "laplace": (LAPLACE, lambda x, m, b: np.exp(-abs(x - m) / b) / (2 * b),
                lambda x, m, b: 0.5 + 0.5 * np.sign(x - m) * (1 - np.exp(-abs(x - m) / b)),
                lambda m, b: (m, 2 * b**2), lambda m, b: (-8, 8)),
    "cauchy": (CAUCHY, lambda x, m, g: 1 / (np.pi * g * (1 + ((x - m) / g) ** 2)),
               lambda x, m, g: 0.5 + np.arctan((x - m) / g) / np.pi,
               lambda m, g: (nan, nan), lambda m, g: (-10, 10)),
}


def median(cdf, p, lo=-100.0, hi=1000.0):
    """Halve the interval again and again, always keeping the point where the CDF crosses 1/2."""
    for _ in range(60):
        middle = (lo + hi) / 2
        lo, hi = (middle, hi) if cdf(np.array(middle), *p) < 0.5 else (lo, middle)
    return round(hi, 6) + 0.0


def top_of(f):
    """Plot height. A density that shoots up to infinity would flatten everything else, so cut it."""
    return 1.12 * min(f.max(), 1.6 * np.quantile(f, 0.99))


# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.5, 1])
left, right = top.subplots(1, 2, width_ratios=[1.4, 1])

p, pdf, cdf, moments, plot_range = ZOO[DISTRIBUTION]
mean, variance = moments(*p)
x = np.linspace(*plot_range(*p), 600)
f = pdf(x, *p)
left.plot(x, f, color="C0", lw=2.5, label=f"{DISTRIBUTION} ({', '.join(f'{v:g}' for v in p)})")
left.fill_between(x, f, color="C0", alpha=0.2, lw=0)
if SHOW_NORMAL and np.isfinite(mean) and np.isfinite(variance):
    left.plot(x, normal_pdf(x, mean, np.sqrt(variance)), "k--", label="normal, same mean and variance")
if np.isfinite(mean):
    left.axvline(mean, color="0.4", ls=":", label="mean")
left.set(title="density f(x)", xlabel="x", xlim=x[[0, -1]], ylim=(0, top_of(f)))
left.legend()

middle = median(cdf, p)
right.plot(x, cdf(x, *p), color="C0", lw=2.5)
right.plot([x[0], middle, middle], [0.5, 0.5, 0], "--", color="0.4", lw=1, label=f"median {middle:.3f}")
right.set(title="CDF F(x) = P(X ≤ x)", xlabel="x", xlim=x[[0, -1]], ylim=(0, 1.05))
right.legend(loc="lower right")

cells = bottom.subplots(2, 5).ravel()
for ax, (name, (p, pdf, _, _, plot_range)) in zip(cells, ZOO.items()):
    x = np.linspace(*plot_range(*p), 300)
    f = pdf(x, *p)
    ax.fill_between(x, f, color="C0" if name == DISTRIBUTION else "0.6", alpha=0.5)
    ax.set(ylim=(0, top_of(f)), yticks=[])
    ax.set_title(f"{name} ({', '.join(f'{v:g}' for v in p)})", fontsize=9)
cells[-1].axis("off")

print(f"{'':<14}{'parameters':<13}{'mean':>8}{'variance':>10}{'median':>9}   (nan = does not exist)")
for name, (p, _, cdf, moments, _) in ZOO.items():
    m, v = moments(*p)
    print(f"{name:<14}{', '.join(f'{q:g}' for q in p):<13}{m:>8.3f}{v:>10.3f}{median(cdf, p):>9.3f}")
plt.show()
