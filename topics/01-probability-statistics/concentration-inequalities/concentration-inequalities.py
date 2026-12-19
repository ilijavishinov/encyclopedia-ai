"""Concentration inequalities: guaranteed limits on how far an average can stray.

Compares the exact probability that an average of n draws exceeds its mean by t with the
bounds of Markov, Chebyshev, Hoeffding and Chernoff, and with the normal approximation.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import xlogy

# --- knobs (same as on the page) ---------------------------------------
X_IS = "coin"      # coin (Bernoulli, bounded in [0, 1]), exponential (mean 1, unbounded)
P = 0.5            # success probability of the coin
N = 100            # number of draws in the average
T = 0.1            # deviation t marked in the plot
SHOW_CLT = True    # the normal approximation, which is not a bound


def markov(t):
    """P(Y >= a) <= E[Y] / a for Y >= 0. Uses the mean only."""
    return mean / (mean + t)


def chebyshev(t):
    """Markov applied to the squared deviation. Uses the variance."""
    return np.minimum(1, variance / (N * t**2))


def hoeffding(t):
    """Uses the range b - a (here 1), so it needs bounded draws."""
    return np.exp(-2 * N * t**2)


def rate(t):
    """Exponent I of the Chernoff bound: the best lambda in  lambda (mean + t) - log E[exp(lambda X)]."""
    if X_IS == "coin":              # KL divergence between coins with bias p + t and p
        q = np.minimum(P + t, 1)
        return xlogy(q, q / P) + xlogy(1 - q, (1 - q) / (1 - P))
    return t - np.log(1 + t)


def chernoff(t):
    """Markov applied to exp(lambda * sum), with the best lambda. Uses the whole distribution."""
    return np.exp(-N * rate(t))


def exact(t):
    """P(average >= mean + t) from the known distribution of a sum of N draws."""
    if X_IS == "coin":
        successes = np.ceil(N * (P + t) - 1e-9)      # the smallest count inside the tail
        return stats.binom.sf(successes - 1, N, P)
    return stats.gamma.sf(N * (1 + t), N)


def normal_approximation(t):
    return stats.norm.sf(t * np.sqrt(N / variance))


# --- compute ------------------------------------------------------------
if X_IS == "coin":
    mean, variance, t_max = P, P * (1 - P), 1 - P
else:
    mean, variance, t_max = 1, 1, 3
t0 = min(T, t_max)
bounds = {"Markov": (markov, "C4"), "Chebyshev": (chebyshev, "C3"),
          "Hoeffding": (hoeffding, "C0"), "Chernoff": (chernoff, "C2")}
if X_IS != "coin":
    del bounds["Hoeffding"]         # an exponential waiting time has no upper limit

# draws needed so that each bound is at most 5%
needed = {"Chebyshev": variance / (0.05 * t0**2), "Chernoff": np.log(20) / rate(t0)}
if X_IS == "coin":
    needed["Hoeffding"] = np.log(20) / (2 * t0**2)

# --- draw ---------------------------------------------------------------
fig, (ax, low) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.5, 1], layout="constrained")
t = np.linspace(t_max / 300, t_max * 0.999, 300)
floor = max(1e-12, min(1e-2, exact(t[-1]) / 3))
ax.plot(t, np.maximum(exact(t), 1e-99), "k", lw=3, label="exact tail")
for name, (bound, color) in bounds.items():
    ax.plot(t, np.maximum(bound(t), 1e-99), color, lw=2, label=name)
    ax.plot(t0, bound(t0), "o", color=color)
ax.plot(t0, exact(t0), "ko")
if SHOW_CLT:
    approximation = np.maximum(normal_approximation(t), 1e-99)
    ax.plot(t, approximation, ":", color="0.4", label="normal approx. (not a bound)")
ax.axvline(t0, color="0.5", ls="--", lw=1)
ax.set(yscale="log", ylim=(floor, 2), xlim=(0, t_max), xlabel="deviation t", ylabel="P(average ≥ mean + t)")
fig.legend(loc="outside upper center", ncols=6)

sd = np.sqrt(variance / N)
if X_IS == "coin":
    average = np.arange(N + 1) / N
    inside = average >= mean + t0 - 1e-9
    height = stats.binom.pmf(np.arange(N + 1), N, P)
    low.bar(average, height, 0.8 / N, color=np.where(inside, "C7", "C0"))
    start, end = mean - 5 * sd - 0.02, mean + max(t0, 5 * sd) + 0.02
    low.set(ylabel="probability", xlim=(max(0, start), min(1, end)))
else:
    average = np.linspace(max(0, 1 - 5 * sd - 0.1), max(1 + t0, 1 + 5 * sd) + 0.1, 500)
    density = stats.gamma.pdf(average, N, scale=1 / N)
    low.plot(average, density, "C0")
    low.fill_between(average, density, color="C0", alpha=0.25)
    low.fill_between(average, density, where=average >= 1 + t0, color="C7", alpha=0.7)
    low.set(ylabel="density", ylim=(0, None))
low.axvline(mean, color="k", ls="--", lw=1.2)
low.axvline(mean + t0, color="C7", lw=1.5)
low.set(xlabel=f"average of {N} draws",
        title=f"dashed: the mean;  red: at least mean + t, total probability {exact(t0):.2g}")

print(f"{X_IS}, n = {N}: how likely is an average of {mean + t0:.3g} or more (mean {mean:g})?\n")
print(f"{'':<12}{'probability':>12}{'n for 5% risk':>16}")
print(f"{'exact':<12}{exact(t0):12.3g}")
for name, (bound, _) in bounds.items():
    print(f"{name:<12}{bound(t0):12.3g}" + (f"{np.ceil(needed[name]):16,.0f}" if name in needed else ""))
print(f"{'normal':<12}{normal_approximation(t0):12.3g}   (an approximation, not a bound)")
plt.show()
