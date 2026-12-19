"""Bayes factors for a coin: fair, or biased by an unknown amount?

Compares how well the two hypotheses predicted the observed number of heads, and
shows how the answer depends on the prior, on the sample size and on the data so far.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import beta, binom

# --- knobs (same as on the page) ---------------------------------------
FLIPS = 100
HEADS = 60
CONCENTRATION = 1.0    # Beta(a, a) prior under H1: 1 = any bias is possible, 100 = only small ones
PRIOR_H1 = 0.5         # prior probability that the coin is biased
TRUE_RATE = 0.6        # heads rate of the simulated coins in the last plot; try 0.5
SEED = 1


def log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def log_prediction_h0(k, n):
    """Fair coin: log P(k heads)."""
    return log_choose(n, k) - n * np.log(2)


def log_prediction_h1(k, n, a):
    """Unknown bias: the binomial probability averaged over the Beta(a, a) prior."""
    return log_choose(n, k) + betaln(k + a, n - k + a) - betaln(a, a)


def bayes_factor_10(k, n, a):
    return np.exp(log_prediction_h1(k, n, a) - log_prediction_h0(k, n))


# --- compute ------------------------------------------------------------
bf10 = bayes_factor_10(HEADS, FLIPS, CONCENTRATION)
posterior_odds = bf10 * PRIOR_H1 / (1 - PRIOR_H1)
p_value = min(1, 2 * binom.sf(max(HEADS, FLIPS - HEADS) - 1, FLIPS, 0.5))
posterior = beta(HEADS + CONCENTRATION, FLIPS - HEADS + CONCENTRATION)
prior = beta(CONCENTRATION, CONCENTRATION)
savage_dickey = prior.pdf(0.5) / posterior.pdf(0.5)         # the same Bayes factor by a different route

concentrations = np.geomspace(0.5, 1000, 400)
by_prior = bayes_factor_10(HEADS, FLIPS, concentrations)

sizes = np.geomspace(10, 100_000, 200)                      # results that always have p ≈ 0.05
just_significant = bayes_factor_10(sizes / 2 + 0.98 * np.sqrt(sizes), sizes, CONCENTRATION)

rng = np.random.default_rng(SEED)
flips_so_far = np.arange(1, 1001)
heads_so_far = (rng.random((24, 1000)) < TRUE_RATE).cumsum(1)
as_data_arrive = bayes_factor_10(heads_so_far, flips_so_far, CONCENTRATION)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["predict", "predict", "predict", "belief", "belief", "belief"],
                              ["prior", "prior", "size", "size", "time", "time"]],
                             figsize=(11, 7), layout="constrained")
k = np.arange(FLIPS + 1)
for curve, color, label in [(log_prediction_h0(k, FLIPS), "C1", "H₀: fair coin"),
                            (log_prediction_h1(k, FLIPS, CONCENTRATION), "C0", "H₁: unknown bias")]:
    ax["predict"].fill_between(k, np.exp(curve), color=color, alpha=0.2)
    ax["predict"].plot(k, np.exp(curve), color=color, lw=2, label=label)
    ax["predict"].plot(HEADS, np.exp(curve[HEADS]), "o", color=color, ms=8)
ax["predict"].axvline(HEADS, color="k", ls="--", lw=1, label="observed")
ax["predict"].set(title=f"what each hypothesis predicted: BF₁₀ = {bf10:.2f}", xlabel="number of heads", ylim=0)
ax["predict"].legend()

rate = np.linspace(0.001, 0.999, 999)
ax["belief"].plot(rate, prior.pdf(rate), "--", color="0.5", lw=2, label="prior")
ax["belief"].plot(rate, posterior.pdf(rate), "C2", lw=2, label="posterior")
ax["belief"].plot([0.5, 0.5], [prior.pdf(0.5), posterior.pdf(0.5)], "ko-", label="Savage–Dickey ratio")
ax["belief"].set(title="belief about the heads rate within H₁", xlabel="heads rate θ", ylim=0)
ax["belief"].legend()

ax["prior"].plot(concentrations, by_prior, "C6", lw=2)
ax["prior"].plot(CONCENTRATION, bf10, "o", color="C6", ms=8)
ax["prior"].set(title="same data, other priors", xlabel="prior concentration a", xscale="log")
ax["size"].plot(sizes, just_significant, "C7", lw=2)
ax["size"].set(title="always p ≈ 0.05", xlabel="number of flips", xscale="log")
ax["time"].plot(flips_so_far, as_data_arrive.T, "C6", lw=0.8, alpha=0.7)
ax["time"].set(title=f"24 coins with heads rate {TRUE_RATE}", xlabel="flips so far", ylim=(1e-2, 1e3))
for name in ["prior", "size", "time"]:
    ax[name].set_yscale("log")
    ax[name].axhline(1, color="k", lw=1)
ax["prior"].yaxis.set_major_formatter("{x:g}")
ax["prior"].yaxis.set_minor_formatter("{x:.2g}")
ax["prior"].set_ylabel("BF₁₀  (above 1: evidence for a bias)")

print(f"{HEADS} heads in {FLIPS} flips, Beta({CONCENTRATION:g}, {CONCENTRATION:g}) prior")
print(f"p-value (two-sided)      {p_value:.4f}")
print(f"BF10 (for a bias)        {bf10:.3g}")
print(f"BF01 (for a fair coin)   {1 / bf10:.3g}")
print(f"Savage-Dickey gives BF10 {savage_dickey:.3g}")
print(f"P(biased | data)         {posterior_odds / (1 + posterior_odds):.1%}")
print(f"best BF10 of any prior   {by_prior.max():.2f} at a = {concentrations[by_prior.argmax()]:.0f}")
n = 10_000
print(f"p = 0.05 with {n:,} flips gives BF01 = {1 / bayes_factor_10(n / 2 + 0.98 * np.sqrt(n), n, CONCENTRATION):.1f}")
plt.show()
