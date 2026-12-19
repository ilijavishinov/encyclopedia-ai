"""Power analysis and sample size.

Computes the power for every combination of effect and sample size, solves for the n
that reaches a target power, and shows why significant small studies exaggerate.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t as t_dist, nct

# --- knobs (same as on the page) ---------------------------------------
DESIGN = "two groups"  # "two groups", "paired" or "conversion rates"
EFFECT = 0.5           # in sd units; for conversion rates the relative lift, e.g. 0.10
N = 32                 # sample size per group (or number of pairs)
ALPHA = 0.05           # false-alarm rate
TARGET = 0.80          # desired power
CORRELATION = 0.5      # between paired measurements
BASE_RATE = 0.05       # conversion rate of the comparison group
SEED = 5
STUDIES = 20000


def signal_to_noise(effect):
    """The effect divided by the noise of one observation; the estimate has standard error 1/sqrt(n)."""
    if DESIGN == "two groups":
        return effect / np.sqrt(2)
    if DESIGN == "paired":
        return effect / np.sqrt(2 * (1 - CORRELATION))
    p0, p1 = BASE_RATE, np.minimum(BASE_RATE * (1 + effect), 0.999)
    return (p1 - p0) / np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))


def power(effect, n):
    """Chance that the test statistic, shifted by the true effect, lands beyond the critical value."""
    shift = signal_to_noise(effect) * np.sqrt(n)
    if DESIGN == "conversion rates":
        critical = norm.ppf(1 - ALPHA / 2)
        return norm.sf(critical - shift) + norm.cdf(-critical - shift)
    df = 2 * n - 2 if DESIGN == "two groups" else n - 1
    critical = t_dist.ppf(1 - ALPHA / 2, df)
    return nct.sf(critical, df, shift) + norm.cdf(-critical - shift)   # the far tail hardly matters


def sample_size(effect):
    """Smallest n that reaches the target power, by bisection."""
    low, high = 3, 10_000_000
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if power(effect, middle) >= TARGET else (middle, high)
    return high


# --- compute ------------------------------------------------------------
needed = sample_size(EFFECT)
rule = ((norm.ppf(1 - ALPHA / 2) + norm.ppf(TARGET)) / signal_to_noise(EFFECT))**2   # closed-form approximation

# many studies of this size: estimate / true effect, and which of them are significant
rng = np.random.default_rng(SEED)
shift = signal_to_noise(EFFECT) * np.sqrt(N)
z = shift + rng.normal(size=STUDIES)
if DESIGN == "conversion rates":
    significant = np.abs(z) > norm.ppf(1 - ALPHA / 2)
else:
    df = 2 * N - 2 if DESIGN == "two groups" else N - 1
    noise_estimate = np.sqrt(rng.chisquare(df, STUDIES) / df)
    significant = np.abs(z / noise_estimate) > t_dist.ppf(1 - ALPHA / 2, df)
reported = z / shift
exaggeration = np.abs(reported[significant]).mean()

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
effects = np.linspace(0.05, 1.2, 80)
sizes = np.geomspace(100, 300_000, 80) if DESIGN == "conversion rates" else np.geomspace(4, 2500, 80)
table = power(*np.meshgrid(effects, sizes))
image = left.pcolormesh(effects, sizes, table, vmin=0, vmax=1, shading="gouraud")
left.contour(effects, sizes, table, levels=[TARGET], colors="white", linewidths=2.5)
left.plot(EFFECT, N, "o", color="C1", ms=10, mec="white", label=f"your plan: power {power(EFFECT, N):.0%}")
left.plot(EFFECT, needed, "*", color="C3", ms=15, mec="white", label=f"needed for {TARGET:.0%}: n = {needed:,}")
left.set(yscale="log", title=f"power, {DESIGN}", ylabel="sample size n", ylim=(sizes[0], sizes[-1]),
         xlabel="relative lift" if DESIGN == "conversion rates" else "true effect (sd units)")
left.legend(loc="upper right", labelcolor="white")
left.grid(False)
fig.colorbar(image, label="power")

bins = np.linspace(1 - min(9, 3.6 / shift), 1 + min(9, 3.6 / shift), 60)
right.hist([reported[~significant], reported[significant]], bins, stacked=True, color=["0.6", "C7"],
           label=["not significant", "significant"])
right.axvline(1, color="C0", lw=2.5, label="the truth")
right.axvline(exaggeration, color="C7", lw=2, ls="--", label=f"average significant study: {exaggeration:.2f}×")
right.set(title=f"what studies with n = {N:,} report", xlabel="reported effect ÷ true effect", yticks=[])
right.set_ylim(0, 1.45 * right.get_ylim()[1])   # room for the legend
right.legend(loc="upper left", ncols=2)

print(f"design                        {DESIGN}, effect {EFFECT}")
print(f"power with n = {N:<15,}{power(EFFECT, N):.1%}")
print(f"n for {TARGET:.0%} power             {needed:,}   (closed form: {rule:,.1f})")
print(f"exaggeration if significant   {exaggeration:.2f}x")
print(f"significant with wrong sign   {(reported[significant] < 0).mean():.1%}")
plt.show()
