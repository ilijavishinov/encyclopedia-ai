"""Law of large numbers & central limit theorem.

Averages many small samples from a very non-normal distribution. The averages
pile up in a bell shape, and one long running average settles on the true mean.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SOURCE = "exponential"  # uniform, exponential, bimodal, die, bernoulli, beta
N = 5                   # how many draws go into each average, 1 to 100
MEANS = 5000            # how many averages (the page starts with 500; Play adds more)
LONG_RUN = 2000         # length of the single sequence in the bottom plot
SEED = 9


def bump(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def arcsine_pdf(x):     # Beta(0.5, 0.5) goes to infinity at both edges, so it is cut at 6
    return np.where((x > 0) & (x < 1), np.minimum(6, 1 / (np.pi * np.sqrt(np.clip(x * (1 - x), 1e-12, 1)))), 0)


# name: (title, true mean, true variance, sampler, density or {value: probability}, plot range)
SOURCES = {
    "uniform": ("Uniform(0, 1)", 1 / 2, 1 / 12, lambda rng, size: rng.random(size),
                lambda x: ((x >= 0) & (x <= 1)).astype(float), (-0.2, 1.2)),
    "exponential": ("Exponential(1)", 1, 1, lambda rng, size: rng.exponential(1, size),
                    lambda x: np.where(x >= 0, np.exp(-np.maximum(x, 0)), 0), (-0.3, 6)),
    "bimodal": ("two separate humps", 0, 4.25, lambda rng, size: rng.choice([-2, 2], size) + rng.normal(0, 0.5, size),
                lambda x: 0.5 * bump(x, -2, 0.5) + 0.5 * bump(x, 2, 0.5), (-4, 4)),
    "die": ("fair die", 3.5, 35 / 12, lambda rng, size: rng.integers(1, 7, size),
            {k: 1 / 6 for k in range(1, 7)}, (0, 7)),
    "bernoulli": ("Bernoulli(0.2)", 0.2, 0.16, lambda rng, size: (rng.random(size) < 0.2).astype(float),
                  {0: 0.8, 1: 0.2}, (-0.5, 1.5)),
    "beta": ("Beta(0.5, 0.5)", 0.5, 0.125, lambda rng, size: rng.beta(0.5, 0.5, size), arcsine_pdf, (-0.1, 1.1)),
}


def histogram_edges(lo, hi):
    """50 bins; for a discrete source, bins that line up with the possible means (multiples of 1/N)."""
    if not isinstance(shape, dict):
        return np.linspace(lo, hi, 51)
    spacing, first = 1 / N, min(shape)
    width = spacing * max(1, np.ceil((hi - lo) / spacing / 90))
    start = first - spacing / 2 + np.floor((lo - first + spacing / 2) / width) * width
    return start + width * np.arange(np.ceil((hi - start) / width) + 1)


# --- compute ------------------------------------------------------------
title, mu, variance, sample, shape, plot_range = SOURCES[SOURCE]
rng = np.random.default_rng(SEED)
means = sample(rng, (MEANS, N)).mean(axis=1)           # one row per average
standard_error = np.sqrt(variance / N)

draws = np.arange(1, LONG_RUN + 1)
running_mean = np.cumsum(sample(rng, LONG_RUN)) / draws
funnel = 2 * np.sqrt(variance / draws)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["source", "means"], ["run", "run"]], figsize=(10, 7),
                             width_ratios=[1, 2], height_ratios=[1.5, 1], layout="constrained")
if isinstance(shape, dict):
    ax["source"].bar(list(shape), list(shape.values()), 0.5, color="C1")
else:
    x = np.linspace(*plot_range, 400)
    ax["source"].plot(x, shape(x), color="C1")
    ax["source"].fill_between(x, shape(x), color="C1", alpha=0.25)
ax["source"].axvline(mu, color="k", ls=":", label=f"μ = {mu:.3g}")
ax["source"].set(title=f"one draw: {title}", xlabel="x", xlim=plot_range, ylim=(0, None))
ax["source"].legend()

edges = histogram_edges(mu - 4.5 * standard_error, mu + 4.5 * standard_error)
counts, _ = np.histogram(means, edges)
ax["means"].bar(edges[:-1], counts / (MEANS * np.diff(edges)), np.diff(edges), align="edge", color="C0", alpha=0.8,
                label=f"{MEANS} averages")
x = np.linspace(edges[0], edges[-1], 400)
ax["means"].plot(x, bump(x, mu, standard_error), "k--", label="CLT prediction N(μ, σ²/n)")
ax["means"].set(title=f"averages of n = {N} draws", xlabel="sample mean", ylabel="density", xlim=edges[[0, -1]])
ax["means"].legend()

ax["run"].fill_between(draws, mu - funnel, mu + funnel, color="C2", alpha=0.2, lw=0, label="μ ± 2σ/√n")
ax["run"].plot(draws, running_mean, color="C0", label="running mean")
ax["run"].axhline(mu, color="0.4", ls=":")
ax["run"].set(title="law of large numbers: the average of one ever longer sequence", xlabel="number of draws",
              xlim=(1, LONG_RUN), ylim=(mu - 2.5 * np.sqrt(variance), mu + 2.5 * np.sqrt(variance)))
ax["run"].legend(loc="upper right", ncols=2)

z = (means - means.mean()) / means.std(ddof=1)
print(f"source               {title}, n = {N}")
print(f"true mean            {mu:.3f}    mean of the averages  {means.mean():.3f}")
print(f"sigma / sqrt(n)      {standard_error:.4f}   sd of the averages    {means.std(ddof=1):.4f}")
print(f"skewness of averages {(z**3).mean():.2f}     (a normal has 0)")
print(f"running mean after {LONG_RUN} draws: {running_mean[-1]:.3f}")
plt.show()
