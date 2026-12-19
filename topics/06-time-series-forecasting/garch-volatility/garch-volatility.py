"""GARCH & volatility models.

Simulates daily returns whose variance remembers past shocks, shows that their
size (but not their direction) is predictable, and recovers the parameters
by maximum likelihood.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALPHA = 0.10        # reaction to yesterday's move
BETA = 0.87         # memory of variance
GAMMA = 0.0         # extra reaction to losses (leverage effect)
CRASH = 0           # size of a forced crash on day 800, in standard deviations
FAT_TAILS = False   # Student-t shocks with 5 degrees of freedom instead of normal ones
SEED = 9

DAYS, AHEAD, CRASH_DAY, WARM_UP = 1000, 100, 800, 300
rng = np.random.default_rng(SEED)
persistence = ALPHA + BETA + GAMMA / 2
omega = max(0.002, 1 - persistence)     # makes the long-run variance equal to 1


def simulate():
    """Return r = sqrt(variance) * shock; the variance reacts to the last return."""
    z = rng.standard_t(5, DAYS + WARM_UP) * np.sqrt(3 / 5) if FAT_TAILS else rng.normal(size=DAYS + WARM_UP)
    if CRASH:
        z[WARM_UP + CRASH_DAY] = -CRASH
    r, variance = np.empty(len(z)), np.empty(len(z))
    v = 1.0
    for t in range(len(z)):
        variance[t], r[t] = v, np.sqrt(v) * z[t]
        v = omega + (ALPHA + GAMMA * (r[t] < 0)) * r[t] ** 2 + BETA * v
    forecast = [v]
    for _ in range(AHEAD - 1):          # tomorrow's expected variance, then one day further each time
        forecast.append(omega + persistence * forecast[-1])
    return r[WARM_UP:], variance[WARM_UP:], np.array(forecast)


def log_likelihood(r, a, b):
    """GARCH(1,1) log-likelihood for whole arrays of a and b; omega is set to match the sample variance."""
    target = np.mean(r**2)
    v, total = np.full_like(a, target), np.zeros_like(a)
    for x2 in r**2:
        total -= 0.5 * (np.log(v) + x2 / v)
        v = target * (1 - a - b) + a * x2 + b * v
    return total


def acf(x, lags=30):
    x = x - x.mean()
    return np.array([x[k:] @ x[:-k] for k in range(1, lags + 1)]) / (x @ x)


# --- compute ------------------------------------------------------------
r, variance, forecast = simulate()
a, b = np.meshgrid(np.linspace(0, 0.4, 41), np.linspace(0, 0.98, 50), indexing="ij")
valid = a + b < 0.999
surface = np.full(a.shape, np.nan)
surface[valid] = log_likelihood(r, a[valid], b[valid])
best = np.unravel_index(np.nanargmax(surface), surface.shape)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["r", "r"], ["acf", "ll"]], figsize=(9, 6.8), height_ratios=[1.2, 1], layout="constrained")
day, future = np.arange(DAYS), np.arange(DAYS, DAYS + AHEAD)
garch, flat = 1.96 * np.sqrt(variance), 1.96 * np.sqrt(np.mean(r**2))
ax["r"].vlines(day, 0, r, lw=0.8, color="C0", label="daily returns")
ax["r"].fill_between(day, -garch, garch, color="C1", alpha=0.2)
ax["r"].plot(day, garch, "C1", lw=1, label="GARCH 95% range")
ax["r"].plot(day, -garch, "C1", lw=1)
ax["r"].fill_between(future, -1.96 * np.sqrt(forecast), 1.96 * np.sqrt(forecast), color="C2", alpha=0.4,
                     label="volatility forecast")
for sign in (-1, 1):
    ax["r"].axhline(sign * flat, ls="--", color="0.4", lw=1, label="constant volatility" if sign > 0 else None)
ax["r"].set(title=f"α = {ALPHA}, β = {BETA}, γ = {GAMMA}", xlabel="trading day", ylabel="return (%)")
ax["r"].legend(loc="upper left", ncols=4)

lags, band = np.arange(1, 31), 1.96 / np.sqrt(DAYS)
ax["acf"].axhspan(-band, band, color="C3", alpha=0.2)
ax["acf"].bar(lags - 0.2, acf(r), 0.4, label="returns")
ax["acf"].bar(lags + 0.2, acf(r**2), 0.4, label="squared returns")
ax["acf"].set(title="direction is unpredictable, size is not", xlabel="lag (days)", ylabel="autocorrelation")
ax["acf"].legend()

relative = np.clip(surface - np.nanmax(surface), -40, 0)
ax["ll"].imshow(relative.T, origin="lower", extent=(0, 0.4, 0, 0.98), aspect="auto", interpolation="bilinear")
ax["ll"].plot([0, 0.4], [1, 0.6], "--", color="0.4", label="α + β = 1")
ax["ll"].plot(ALPHA, BETA, "C1o", ms=8, label="true values")
ax["ll"].plot(a[best], b[best], "kx", ms=9, mew=2.5, label="best fit")
ax["ll"].set(title="log-likelihood of the sample", xlabel="α", ylabel="β", ylim=(0, 1))
ax["ll"].grid(False)
ax["ll"].legend(loc="lower left")

outside = abs(r) > flat
print(f"persistence              {persistence:.3f}")
if 0 < persistence < 1:
    print(f"half-life of a shock     {np.log(0.5) / np.log(persistence):.1f} days")
print(f"best fit                 α = {a[best]:.2f}, β = {b[best]:.2f}")
print(f"kurtosis (normal = 3)    {np.mean(r**4) / np.mean(r**2) ** 2:.1f}")
print(f"outside constant range   {outside.mean():.1%} of all days, {outside[1:][outside[:-1]].mean():.1%} after such a day")
print(f"outside GARCH range      {np.mean(abs(r) > garch):.1%}")
plt.show()
