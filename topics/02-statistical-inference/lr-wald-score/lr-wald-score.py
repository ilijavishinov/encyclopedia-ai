"""Likelihood ratio, Wald and score tests.

Measures how far a claimed value lies from the peak of the log-likelihood in three ways
(height, distance, slope), and computes how often each test is wrong when the claim is true.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import xlogy

# --- knobs (same as on the page) ---------------------------------------
MODEL = "coin"    # coin (share p), poisson (rate), exponential (mean), normal (mean, sd 1)
N = 20            # sample size
OBSERVED = 0.8    # the estimate (the peak); page defaults: 0.8, 1.5, 2.0, 0.8
CLAIM = 0.6       # the hypothesised value; page defaults: 0.6, 1.0, 1.2, 0.4
OTHER_SCALE = False  # True: measure Wald's distance on the log-odds (coin) or log scale
LIMIT = stats.chi2.ppf(0.95, 1)


def loglik(t, est):
    """Log-likelihood per observation; it only depends on the data through the estimate."""
    return {"coin": lambda: xlogy(est, t) + xlogy(1 - est, 1 - t), "poisson": lambda: xlogy(est, t) - t,
            "exponential": lambda: -np.log(t) - est / t, "normal": lambda: -0.5 * (est - t) ** 2}[MODEL]()


def information(t):
    return {"coin": lambda: 1 / (t * (1 - t)), "poisson": lambda: 1 / t, "exponential": lambda: 1 / t**2,
            "normal": lambda: np.ones_like(t)}[MODEL]()


def rescaled(t):
    """The parameter on the other scale, and the information about it there."""
    if MODEL == "coin":
        return np.log(t / (1 - t)), t * (1 - t)
    if MODEL == "normal":
        return t, 1.0
    return np.log(t), t if MODEL == "poisson" else 1.0


def statistics(claim, est):
    """The three test statistics. All are compared with the same chi-square limit."""
    claim, est = np.broadcast_arrays(np.asarray(claim, float), np.asarray(est, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = 2 * N * (loglik(est, est) - loglik(claim, est))
        slope = N * (est - claim) * information(claim)        # true for all four models
        score = slope**2 / (N * information(claim))
        wald = N * (est - claim) ** 2 * information(est)
        if OTHER_SCALE:
            wald = N * rescaled(est)[1] * (rescaled(est)[0] - rescaled(claim)[0]) ** 2
            wald = np.where(np.isnan(wald), 0, wald)          # 0 or n successes: no evidence at all
        elif MODEL in ("coin", "poisson"):
            wald = np.where((est == 0) | ((est == 1) & (MODEL == "coin")), np.inf, wald)
    return np.array([ratio, wald, score])


def false_positive_rate(truth):
    """Add up the probability of every outcome that makes a test reject a true claim."""
    if MODEL == "coin":
        k = np.arange(N + 1)
        est, p = k / N, stats.binom.pmf(k, N, truth)
    elif MODEL == "poisson":
        k = np.arange(stats.poisson.ppf(1 - 1e-12, N * truth) + 1)
        est, p = k / N, stats.poisson.pmf(k, N * truth)
    else:
        q = (np.arange(4000) + 0.5) / 4000                    # equally likely slices
        p = np.full(4000, 1 / 4000)
        exponential = MODEL == "exponential"
        est = stats.gamma.ppf(q, N, scale=truth / N) if exponential else stats.norm.ppf(q, truth, N**-0.5)
    return (statistics(truth, est) > LIMIT) @ p


# --- compute ------------------------------------------------------------
est = round(OBSERVED * N) / N if MODEL in ("coin", "poisson") else OBSERVED
values = statistics(CLAIM, est)
low, high = {"coin": (0.005, 0.995), "poisson": (0.03, 6), "exponential": (0.1, 6), "normal": (-2, 3)}[MODEL]
center = np.clip(est, low, high)
se = 1 / np.sqrt(N * information(np.clip(est, 0.5 / N, 1 - 0.5 / N) if MODEL == "coin" else center))
t = np.linspace(max(low, min(est - 4.2 * se, CLAIM - 1.2 * se)),
                min(high, max(est + 4.2 * se, CLAIM + 1.2 * se)), 500)
truths = np.linspace(max(low, 0.02), high * 0.98, 121)
rates = np.array([false_positive_rate(v) for v in truths])

# --- draw ---------------------------------------------------------------
names, colors = ["likelihood ratio (height)", "Wald (distance)", "score (slope)"], ["C0", "C1", "C2"]
fig, (top, mid, bottom) = plt.subplots(3, 1, figsize=(8, 10), height_ratios=[1.5, 1, 0.8],
                                       layout="constrained")
peak = N * loglik(center, est)
drop = N * loglik(CLAIM, est) - peak
slope = N * (est - CLAIM) * information(CLAIM)
top.plot(t, N * loglik(t, est) - peak, "k", lw=2.2)
top.plot([CLAIM, CLAIM], [0, drop], color="C0", lw=4, label="height: likelihood ratio")
top.plot([est, CLAIM], [0, 0], color="C1", lw=4, label="distance: Wald")
dx = 0.12 * np.ptp(t) * min(1, 3 / (abs(slope) * 0.12 * np.ptp(t) + 1e-9))
top.plot([CLAIM - dx, CLAIM + dx], [drop - slope * dx, drop + slope * dx], color="C2", lw=4,
         label="slope: score")
top.plot(est, 0, "ko", ms=8)
top.plot(CLAIM, drop, "o", color="C7", ms=9)
top.set(title=f"{MODEL}: log-likelihood, estimate {est:g} (black) and claim {CLAIM:g} (red)",
        xlabel="parameter",
        ylabel="log-likelihood − max", ylim=(min(-5.5, 1.35 * drop), 0.8))
top.legend(loc="lower center")
for name, color, curve in zip(names, colors, statistics(t, est)):
    mid.plot(t, curve, color=color, label=name)
mid.axhline(LIMIT, color="C7", ls="--", label=f"limit {LIMIT:.2f}")
mid.axvline(CLAIM, color="C7", lw=1)
mid.set(ylim=(0, 11), xlabel="claim (accepted where a curve is below the limit)", ylabel="statistic")
mid.legend(loc="upper center", ncols=2)
for name, color, rate in zip(names, colors, rates.T):
    bottom.plot(truths, rate, color=color)
bottom.axhline(0.05, color="C7", ls="--")
bottom.set(ylim=(0, 0.22), xlabel="true value = claim", title="actual false-positive rate (should be 5%)")

for name, value in zip(names, values):
    verdict = "reject" if value > LIMIT else "keep"
    print(f"{name:<27}{value:6.2f}   p = {stats.chi2.sf(value, 1):.3f}   {verdict}")
if MODEL == "coin":
    print("false-positive rate at p = 0.1:  " + " / ".join(f"{r:.1%}" for r in false_positive_rate(0.1)))
plt.show()
