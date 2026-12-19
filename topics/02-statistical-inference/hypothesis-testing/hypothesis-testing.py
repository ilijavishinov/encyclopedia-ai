"""Hypothesis testing: is the effect real or just noise?

Runs the same two-sided z-test on many simulated experiments and compares how
often it rejects with the power formula.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
DELTA = 0.4          # true effect in units of sigma; 0 = the null hypothesis is true
N = 25               # sample size of one experiment
ALPHA = 0.05         # significance level
EXPERIMENTS = 1000
SEED = 5


def z_test(x):
    """Test "the mean is 0" for every row of x. The noise level sigma = 1 is known."""
    z = x.mean(axis=1) / (1 / np.sqrt(x.shape[1]))   # distance from 0 in standard errors
    return z, 2 * norm.sf(abs(z))                    # chance of landing at least this far out under H0


def power(delta, n, alpha):
    """Chance that the test rejects when the true effect is delta."""
    z_critical, shift = norm.ppf(1 - alpha / 2), delta * np.sqrt(n)
    return norm.cdf(shift - z_critical) + norm.cdf(-shift - z_critical)


# --- compute ------------------------------------------------------------
x = np.random.default_rng(SEED).normal(DELTA, 1, (EXPERIMENTS, N))
z, p = z_test(x)
rejected = p < ALPHA
standard_error = 1 / np.sqrt(N)
critical = norm.ppf(1 - ALPHA / 2) * standard_error

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["sampling", "sampling"], ["p", "power"]], figsize=(9, 7), layout="constrained")
grid = np.linspace(-4 * standard_error, DELTA + 4 * standard_error, 500)
null, alternative = norm.pdf(grid, 0, standard_error), norm.pdf(grid, DELTA, standard_error)
reject = abs(grid) >= critical
a = ax["sampling"]
a.plot(grid, null, "k", label="x̄ if H₀ is true")
a.fill_between(grid, null, where=reject, color="C7", alpha=0.35, label="α: false alarm")
if DELTA > 0:
    a.plot(grid, alternative, "C0", lw=2.2, label="x̄ under the true effect")
    a.fill_between(grid, alternative, where=~reject, color="C3", alpha=0.35, label="β: real effect missed")
    a.fill_between(grid, alternative, where=reject, color="C2", alpha=0.3, label="power: real effect found")
a.vlines([-critical, critical], 0, 1.1 * null.max(), color="C7", ls="--", lw=1.2)
a.vlines(x[0].mean(), 0, 1.1 * null.max(), color="C6", lw=2.2, label="x̄ of the first experiment")
a.set(title=f"reject H₀ when |x̄| > {critical:.3f}", xlabel="sample mean x̄ (units of σ)", ylabel="density")
a.set_ylim(0, 1.5 * null.max())
a.legend(ncols=3, loc="upper center")

density, edges = np.histogram(p, np.linspace(0, 1, 21), density=True)
centers = (edges[1:] + edges[:-1]) / 2
ax["p"].bar(centers, density, 0.05, color=np.where(centers < ALPHA, "C7", "C0"), edgecolor="white")
ax["p"].axhline(1, color="0.5", ls=":", label="flat: no effect at all")
ax["p"].set(title=f"p-values of {EXPERIMENTS} experiments", xlabel="p-value", ylabel="density")
ax["p"].legend()

sizes = np.arange(2, 201)
ax["power"].plot(sizes, power(DELTA, sizes, ALPHA), "C2", lw=2.2)
ax["power"].plot(N, power(DELTA, N, ALPHA), "o", color="C2", ms=8, label=f"now: n = {N}")
ax["power"].axhline(0.8, color="0.5", ls=":", label="80%, a common target")
ax["power"].set(title="power grows with the sample size", xlabel="sample size n", ylabel="power",
                ylim=(0, 1.05))
ax["power"].legend(loc="lower right")

print(f"critical |x̄|          {critical:.3f}")
print(f"power by formula       {power(DELTA, N, ALPHA):.1%}")
print(f"first experiment       x̄ = {x[0].mean():.3f}, z = {z[0]:.2f}, p = {p[0]:.3g}")
name = "false-positive rate" if DELTA == 0 else "rejection rate"
print(f"{name:<22} {rejected.mean():.1%} of {EXPERIMENTS}")
enough = np.flatnonzero(power(DELTA, np.arange(1, 10_001), ALPHA) >= 0.8)
print(f"n for 80% power        {enough[0] + 1 if len(enough) else 'more than 10000'}")
plt.show()
