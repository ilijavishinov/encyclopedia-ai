"""Probabilistic regression scoring: CRPS, log score & PIT.

Grades normal forecasts that may be too narrow, too wide or biased, with the
PIT histogram and two proper scoring rules, the CRPS and the log score.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
SPREAD = 1.0          # forecast sigma / true sigma, 0.3 .. 3 (below 1 = overconfident)
BIAS = 0.0            # shift of the forecast mean, -1 .. 1
HEAVY_TAILS = False   # True: outcomes follow a Student-t, the forecast stays normal
CASE = 0              # the forecast drawn in the bottom plot
N = 2000
BINS = 10
SEED = 19


def simulate(rng):
    """True mean, true standard deviation and outcome of every case."""
    mu, sd = rng.normal(10, 3, N), rng.uniform(0.5, 1.5, N)
    # a t distribution with 3 degrees of freedom has variance 3: divide by √3 for the same spread
    noise = rng.standard_t(3, N) / np.sqrt(3) if HEAVY_TAILS else rng.normal(size=N)
    return mu, sd, mu + sd * noise


def crps(mu, sd, y):
    """Closed form for a normal forecast, in the units of y."""
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def log_score(mu, sd, y):
    """Negative log density of the forecast at the outcome."""
    return 0.5 * ((y - mu) / sd) ** 2 + np.log(sd) + 0.5 * np.log(2 * np.pi)


# --- compute ------------------------------------------------------------
mu, sd, y = simulate(np.random.default_rng(SEED))
forecast_mu, forecast_sd = mu + BIAS, SPREAD * sd
pit = norm.cdf((y - forecast_mu) / forecast_sd)          # where each outcome falls in its own forecast
density = np.histogram(pit, BINS, (0, 1))[0] / N * BINS
outside = np.mean((pit < 0.05) | (pit > 0.95))
band = 2 * np.sqrt((BINS - 1) / N)                       # ±2 standard errors of one bar if pit is uniform

spreads = np.logspace(np.log10(0.3), np.log10(3), 61)
scores = {"mean CRPS": np.array([crps(forecast_mu, s * sd, y).mean() for s in spreads]),
          "mean log score": np.array([log_score(forecast_mu, s * sd, y).mean() for s in spreads])}

# the definition of the CRPS, for one case: area of the squared gap between two CDFs
m, s, outcome = forecast_mu[CASE], forecast_sd[CASE], y[CASE]
z = np.linspace(min(m - 4 * s, outcome) - 0.5, max(m + 4 * s, outcome) + 0.5, 4001)
F, step = norm.cdf(z, m, s), (z >= outcome).astype(float)
area = np.sum((F - step) ** 2) * (z[1] - z[0])

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 9.5), layout="constrained")
top.axhspan(1 - band, 1 + band, color="k", alpha=0.1, label="±2 SE noise band")
top.bar((np.arange(BINS) + 0.5) / BINS, density, 0.97 / BINS, color="C0", label="PIT histogram")
top.axhline(1, color="k", ls="--", lw=1.4, label="uniform = calibrated")
top.set(title=f"PIT: spread factor {SPREAD}, bias {BIAS}", xlabel="PIT value u = F(y)", ylabel="density",
        xlim=(0, 1), ylim=(0, 1.35 * max(1.5, density.max())))
top.legend(loc="upper center", ncols=3)

for (name, values), color in zip(scores.items(), ["C1", "C6"]):
    best = values.argmin()
    relative = 1 + (values - values[best]) / abs(values[best])
    middle.plot(spreads, relative, color=color, lw=2.2, label=f"{name} (best at {spreads[best]:.2f})")
    middle.plot(spreads[best], 1, "o", color=color, ms=7)
middle.axvline(1, color="0.7", ls="--", lw=1)
middle.axvline(SPREAD, color="k", ls=":", lw=1.2, label="your spread factor")
middle.set(title="scores at every spread factor: lower is better",
           xlabel="forecast spread factor (log scale)",
           ylabel="1 + excess / |best|", xscale="log", xlim=(0.3, 3), ylim=(0.97, 2))
middle.set_xticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
middle.minorticks_off()
middle.legend(loc="upper right")

bottom.fill_between(z, F, step, color="C1", alpha=0.3, label=f"gap (its square integrates to {area:.3f})")
bottom.plot(z, F, color="C0", lw=2, label="predicted CDF")
bottom.plot(z, step, "k", lw=1.8, label="outcome as a step")
bottom.set(title=f"CRPS of case {CASE}", xlabel="z", ylabel="CDF", xlim=(z[0], z[-1]), ylim=(0, 1.05))
bottom.legend(loc="upper left")

print(f"mean CRPS            {crps(forecast_mu, forecast_sd, y).mean():.4f}")
print(f"mean log score       {log_score(forecast_mu, forecast_sd, y).mean():.4f}")
print(f"outside central 90%  {outside:.1%}")
print(f"sharpness, mean σ    {forecast_sd.mean():.3f}")
print(f"MAE of the mean      {np.mean(abs(y - forecast_mu)):.3f}")
print(f"case {CASE}: CRPS from the formula {crps(m, s, outcome):.3f}, from the area {area:.3f}")
plt.show()
