"""Exponential smoothing & Holt–Winters.

Follows a monthly series with running estimates of its level, trend and season,
then extends them to forecast the next two years, which the model never sees.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SERIES = "seas"   # level (noisy level), trend, seas (trend + seasonality)
MODEL = "hw"      # ses (level only), holt (level + trend), hw (Holt–Winters: level + trend + season)
ALPHA = 0.3       # level: how far to move towards each new value
BETA = 0.05       # trend
GAMMA = 0.2       # season
OPTIMISE = False  # True: replace the three values by the best ones on a grid
SEED = 1

M, N_TRAIN, HORIZON = 12, 96, 24   # season length, months seen by the model, months to forecast


def make_series(rng):
    n = N_TRAIN + HORIZON
    t = np.arange(n)
    level = 10 + np.cumsum(rng.normal(0, 0.3 if SERIES == "level" else 0.1, n))   # drifts slowly
    trend = 0 if SERIES == "level" else 0.08 * t
    wave = 2 * np.sin(2 * np.pi * t / M) + 1.2 * np.cos(4 * np.pi * t / M) if SERIES == "seas" else 0
    return level + trend + wave + rng.normal(0, 0.5, n)


def smooth(y, alpha, beta, gamma):
    """Run through the data once. Returns one-step-ahead fits, the forecast, and the three components."""
    use_trend, use_season = MODEL != "ses", MODEL == "hw"
    # start: level = mean of year 1, trend = rise from year 1 to year 2, season = year 1 minus its mean
    level = y[:M].mean()
    trend = (y[M:2 * M].mean() - level) / M if use_trend else 0.0
    season = y[:M] - level if use_season else np.zeros(M)
    fits, parts = [], []
    for t, value in enumerate(y):
        fits.append(level + trend + season[t % M])   # forecast made before seeing this value
        old_level = level
        level = alpha * (value - season[t % M]) + (1 - alpha) * (level + trend)
        if use_trend:
            trend = beta * (level - old_level) + (1 - beta) * trend
        if use_season:
            season[t % M] = gamma * (value - level) + (1 - gamma) * season[t % M]
        parts.append((level, trend, season[t % M]))
    ahead = np.arange(HORIZON)
    forecast = level + (ahead + 1) * trend + season[(len(y) + ahead) % M]
    return np.array(fits), forecast, np.array(parts)


def one_step_rmse(y, fits):
    return np.sqrt(np.mean((y[M:] - fits[M:]) ** 2))   # the first year was used to start the model


def grid_search(y):
    betas = [0.0] if MODEL == "ses" else np.linspace(0, 0.5, 11)
    gammas = np.linspace(0, 0.8, 9) if MODEL == "hw" else [0.0]
    grid = [(a, b, g) for a in np.linspace(0.02, 0.98, 25) for b in betas for g in gammas]
    return min(grid, key=lambda abg: one_step_rmse(y, smooth(y, *abg)[0]))


# --- compute ------------------------------------------------------------
data = make_series(np.random.default_rng(SEED))
y, future = data[:N_TRAIN], data[N_TRAIN:]
alpha, beta, gamma = grid_search(y) if OPTIMISE else (ALPHA, BETA, GAMMA)
fits, forecast, parts = smooth(y, alpha, beta, gamma)
rmse = one_step_rmse(y, fits)
# approximate band: errors of the level add up the further we look ahead
half = 1.96 * rmse * np.sqrt(1 + np.arange(HORIZON) * alpha**2)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["series"] * 3, ["level", "trend", "season"]], figsize=(9, 6.5),
                             height_ratios=[2.2, 1], layout="constrained")
t, t_future = np.arange(N_TRAIN), np.arange(N_TRAIN, N_TRAIN + HORIZON)
main = ax["series"]
main.axvspan(N_TRAIN, N_TRAIN + HORIZON, color="k", alpha=0.04)
main.plot(t, y, lw=1.5, label="observed")
main.plot(t_future, future, color="C0", ls="--", lw=1.3, label="future (hidden from the model)")
main.plot(t[M:], fits[M:], color="C1", lw=1.6, alpha=0.8, label="one-step-ahead fits")
main.plot(t_future, forecast, color="C1", lw=2.8, label="forecast ± approx. 95% band")
main.fill_between(t_future, forecast - half, forecast + half, color="C1", alpha=0.18)
title = {"ses": "Simple exponential smoothing", "holt": "Holt", "hw": "Holt–Winters"}[MODEL]
main.set(title=f"{title}: α = {alpha:.2f}" + (f", β = {beta:.2f}" if MODEL != "ses" else "")
         + (f", γ = {gamma:.2f}" if MODEL == "hw" else ""),
         xlabel="time (months)", xlim=(0, N_TRAIN + HORIZON))
main.margins(y=0.15)
main.legend(loc="upper left", ncols=2)
names = {"level": "level ℓ", "trend": "trend b (change per month)", "season": "season s"}
for i, (key, name) in enumerate(names.items()):
    ax[key].plot(parts[:, i], color=f"C{[2, 6, 4][i]}")
    ax[key].set(title=name, xlabel="time")

print(f"in-sample one-step RMSE     {rmse:.3f}")
print(f"forecast MAE ({HORIZON} steps)     {np.abs(forecast - future).mean():.3f}")
print(f"effective memory 1/α        {1 / alpha:.1f} steps")
plt.show()
