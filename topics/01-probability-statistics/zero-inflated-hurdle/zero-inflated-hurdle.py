"""Zero-inflated & hurdle models: counts with too many zeros.

Simulates counts, fits four count models by maximum likelihood and compares them
with AIC and with hanging rootograms (observed vs expected frequency of each count).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "zip"   # what generates the data: zip, hurdle, nb, pois
LAMBDA = 3.0    # mean of the count process
P_ZERO = 0.35   # pi (zip) or p0 (hurdle): probability of the extra zero
N = 500         # number of units
SEED = 1
NB_SIZE = 1.5   # size of the negative binomial that generates the "nb" data

rng = np.random.default_rng(SEED)


def simulate():
    y = rng.poisson(LAMBDA, N)
    if TRUTH == "nb":             # every unit has its own Poisson mean, drawn from a gamma
        y = rng.poisson(rng.gamma(NB_SIZE, LAMBDA / NB_SIZE, N))
    if TRUTH == "hurdle":         # those who cross the hurdle redraw until the count is positive
        while (zero := y == 0).any():
            y[zero] = rng.poisson(LAMBDA, zero.sum())
    if TRUTH in ("zip", "hurdle"):
        y[rng.random(N) < P_ZERO] = 0
    return y


def poisson(k, lam):
    return np.exp(k * np.log(lam) - lam - gammaln(k + 1))


def negative_binomial(k, size, mean):
    log_choose = gammaln(k + size) - gammaln(size) - gammaln(k + 1)
    return np.exp(log_choose + size * np.log(size / (size + mean)) + k * np.log(mean / (size + mean)))


def log_likelihood(pmf):
    values, how_often = np.unique(y, return_counts=True)
    return how_often @ np.log(pmf(values))


# Every fit returns (probability of count k, number of parameters, estimates as text).
def fit_poisson():
    return lambda k: poisson(k, mean), 1, f"λ = {mean:.2f}"


def fit_negative_binomial():
    """The best mean is the sample mean; search the size on a log scale."""
    cost = lambda log_size: -log_likelihood(lambda k: negative_binomial(k, np.exp(log_size), mean))
    size = np.exp(minimize_scalar(cost, bounds=(-4, 8), method="bounded").x)
    text = f"size = {size:.2f}" if size < 1000 else "size > 1000 (≈ Poisson)"
    return lambda k: negative_binomial(k, size, mean), 2, text


def fit_zero_inflated():
    """EM: guess how many zeros are structural, refit, repeat."""
    pi = max(0.01, n0 / N - np.exp(-mean))
    lam = mean / (1 - pi)
    for _ in range(500):
        structural = n0 * pi / (pi + (1 - pi) * np.exp(-lam))   # E step
        pi = structural / N                                     # M step
        lam = mean * N / (N - structural)
    return lambda k: pi * (k == 0) + (1 - pi) * poisson(k, lam), 2, f"π = {pi:.3f}, λ = {lam:.2f}"


def fit_hurdle():
    """Two separate fits: the share of zeros, and a zero-truncated Poisson for the rest."""
    p0, low, high = n0 / N, 1e-9, 200.0
    mean_positive = y[y > 0].mean() if n0 < N else 1.0
    for _ in range(100):          # bisection: lam / (1 - exp(-lam)) = mean of the positive counts
        lam = (low + high) / 2
        low, high = (lam, high) if lam / -np.expm1(-lam) < mean_positive else (low, lam)
    lam = max(lam, 1e-6)
    pmf = lambda k: np.where(k == 0, p0, (1 - p0) * poisson(k, lam) / -np.expm1(-lam))
    return pmf, 2, f"p₀ = {p0:.3f}, λ = {lam:.2f}"


# --- compute ------------------------------------------------------------
y = simulate()
n0, mean = (y == 0).sum(), max(y.mean(), 1e-9)
models = {"Poisson": fit_poisson(), "negative binomial": fit_negative_binomial(),
          "zero-inflated Poisson": fit_zero_inflated(), "hurdle Poisson": fit_hurdle()}
colors = dict(zip(models, ["C3", "C2", "C0", "C1"]))
aic = {name: 2 * n_par - 2 * log_likelihood(pmf) for name, (pmf, n_par, _) in models.items()}

ks = np.arange(np.clip(y.max(), 8, 25) + 1)
observed = np.array([(y == k).sum() for k in ks])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fits", "fits"], ["Poisson", "negative binomial"],
                              ["zero-inflated Poisson", "hurdle Poisson"]],
                             figsize=(9, 8.5), height_ratios=[1.5, 1, 1], layout="constrained")
ax["fits"].bar(ks, observed, color="0.8", label="observed")
for j, (name, (pmf, _, _)) in enumerate(models.items()):
    expected = N * pmf(ks)
    ax["fits"].plot(ks + (j - 1.5) * 0.06, expected, "o-", ms=4, color=colors[name], label=name)
    # hanging rootogram: a bar of height √observed hangs from √expected
    top, height = np.sqrt(expected), np.sqrt(observed)
    ax[name].bar(ks, height, 0.76, bottom=top - height, color="0.8", edgecolor="0.5")
    ax[name].plot(ks, top, "o-", ms=3.5, color=colors[name])
    ax[name].axhline(0, color="k", lw=1.2)
    ax[name].use_sticky_edges = False    # leave some room below the bars
    ax[name].margins(y=0.08)
    ax[name].set(title=f"rootogram: {name}, AIC {aic[name]:.0f}", xlabel="count k", ylabel="√ frequency")
ax["fits"].set(title="observed counts and the four fits", xlabel="count k", ylabel="number of units")
ax["fits"].legend()

print(f"observed zeros     {n0} of {N} ({n0 / N:.1%})")
print(f"mean / variance    {y.mean():.2f} / {y.var(ddof=1):.2f}\n")
print(f"{'model':<24}{'zeros predicted':>15}{'AIC':>8}   estimates")
for name, (pmf, _, text) in models.items():
    print(f"{name:<24}{N * pmf(np.array([0]))[0]:>15.0f}{aic[name]:>8.0f}   {text}")
print(f"\nbest by AIC        {min(aic, key=lambda name: round(aic[name], 2))}")
plt.show()
