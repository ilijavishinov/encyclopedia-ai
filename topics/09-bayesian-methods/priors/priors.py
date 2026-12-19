"""Choosing priors: informative, weakly informative & Jeffreys.

Updates several Beta priors on a success rate with the same data, on three
different scales, and measures how often each prior's 95% interval is right.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
PRIOR = "informative"    # any key of PRIORS
CENTRE = 0.2             # informative prior: its centre ...
WORTH = 40               # ... and how many imaginary observations it is worth
TRUE_RATE = 0.5
N = 20                   # observations
SCALE = "rate"           # rate, log-odds, angle
SEED = 3

PRIORS = {               # name: imaginary (successes, failures)
    "flat": (1, 1),
    "Jeffreys": (0.5, 0.5),
    "weakly informative": (2, 6),
    "informative": (CENTRE * WORTH, (1 - CENTRE) * WORTH),
    "flat in log-odds": (0.01, 0.01),
}
SCALES = {               # name: (range, rate as a function of x, |d rate / dx| as a function of the rate)
    "rate": ((0, 1), lambda x: x, lambda t: np.ones_like(t)),
    "log-odds": ((-6, 6), lambda x: 1 / (1 + np.exp(-x)), lambda t: t * (1 - t)),
    "angle": ((0, np.pi), lambda x: np.sin(x / 2) ** 2, lambda t: np.sqrt(t * (1 - t))),
}


def interval(a, b, level=0.95):
    return stats.beta.ppf([(1 - level) / 2, (1 + level) / 2], a, b)


def density_on_scale(x, a, b, scale):
    """A density changes shape on another scale: multiply by how much the scale is stretched."""
    _, rate, stretch = SCALES[scale]
    return stats.beta.pdf(rate(x), a, b) * stretch(rate(x))


def coverage(a, b, n, rates):
    """Exact: add the probabilities of all counts whose 95% interval contains the true rate."""
    total = np.zeros_like(rates)
    for k in range(n + 1):
        low, high = interval(a + k, b + n - k)
        total += stats.binom.pmf(k, n, rates) * ((low <= rates) & (rates <= high))
    return total


def conflict(k, n, a, b):
    """Two-sided tail probability of the observed count under the prior alone (beta-binomial)."""
    prior_predictive = stats.betabinom(n, a, b)
    return min(1, 2 * min(prior_predictive.cdf(k), prior_predictive.sf(k - 1)))


# --- compute ------------------------------------------------------------
success = np.random.default_rng(SEED).random(N) < TRUE_RATE
k = success.sum()
a, b = PRIORS[PRIOR]
seen = np.arange(N + 1)                       # the analysis repeated after every observation
wins = np.r_[0, np.cumsum(success)]
running = np.array([interval(a + w, b + m - w) for m, w in zip(seen, wins)])
rates = np.linspace(0.005, 0.995, 331)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["dens", "dens"], ["seq", "cov"]], figsize=(9, 7), layout="constrained")
low, high = SCALES[SCALE][0]
x = np.linspace(low + 1e-4, high - 1e-4, 800)
posterior = density_on_scale(x, a + k, b + N - k, SCALE)
rate = SCALES[SCALE][1](x)
loglik = k * np.log(rate) + (N - k) * np.log(1 - rate)
colour = f"C{list(PRIORS).index(PRIOR) + 1}"
ax["dens"].plot(x, density_on_scale(x, a, b, SCALE), colour, label=f"{PRIOR} prior Beta({a:g}, {b:g})")
ax["dens"].plot(x, np.exp(loglik - loglik.max()) * posterior[12:-12].max(), "--", color="0.45", label="likelihood (rescaled)")
ax["dens"].fill_between(x, posterior, alpha=0.2)
ax["dens"].plot(x, posterior, "C0", lw=2.5, label=f"posterior Beta({a + k:g}, {b + N - k:g})")
ax["dens"].set(title=f"belief before and after {k} successes in {N} trials", xlabel=SCALE, ylabel="density",
               ylim=(0, posterior[12:-12].max() * 1.2))
ax["dens"].legend()

for i, (name, (p, q)) in enumerate(PRIORS.items()):
    ax["seq"].plot(seen, (p + wins) / (p + q + seen), color=f"C{i + 1}", lw=3 if name == PRIOR else 1.3, label=name)
ax["seq"].fill_between(seen, *running.T, color="0.6", alpha=0.25, label="95% interval (chosen prior)")
ax["seq"].axhline(TRUE_RATE, color="k", ls=":")
ax["seq"].set(title="estimate as data arrive", xlabel="observations so far", ylabel="posterior mean", ylim=(0, 1))
ax["seq"].legend(ncols=2, fontsize=7.5)

for name, color in {"flat": "C1", "Jeffreys": "C2", PRIOR: colour}.items():
    cover = coverage(*PRIORS[name], N, rates)
    ax["cov"].plot(rates, cover, color=color, lw=1.6, label=f"{name}: average {cover.mean():.1%}")
ax["cov"].axhline(0.95, color="k", ls="--", lw=1)
ax["cov"].set(title=f"how often the 95% interval is right (n = {N})", xlabel="true rate", ylabel="coverage", ylim=(0.5, 1.01))
ax["cov"].legend(loc="lower center")

print(f"data                  {k} of {N} = {k / N:.1%}")
print(f"prior weight          {(a + b) / (a + b + N):.0%}")
print(f"prior-data conflict p {conflict(k, N, a, b):.3f}")
print(f"{'prior':<22}{'posterior mean':>15}   95% interval")
for name, (p, q) in PRIORS.items():
    lo, hi = interval(p + k, q + N - k)
    print(f"{name:<22}{(p + k) / (p + q + N):>15.1%}   {lo:.1%} to {hi:.1%}")
plt.show()
