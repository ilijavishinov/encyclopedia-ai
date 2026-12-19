"""Percentage & scaled errors: MAPE, sMAPE, MASE.

Scores forecasts of a seasonal demand series that are systematically too low or
too high, and shows which amount of bias each metric likes best.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LEVEL = 30       # average demand, 2 .. 40: how far the series is from zero
BIAS = 1.0       # forecast = BIAS x true mean
SEED = 48
TRAIN, TEST = 48, 48  # months
SEASON = 12
NOISE = 0.35     # size of the multiplicative noise


def simulate(rng):
    """True mean and observed demand of every month."""
    t = np.arange(TRAIN + TEST)
    mean = LEVEL * (1 + 0.5 * np.sin(2 * np.pi * t / SEASON))
    # log-normal noise with mean 1 (skewed, like most demand data) plus a little additive noise
    skewed = np.exp(NOISE * rng.normal(size=len(t)) - NOISE**2 / 2)
    demand = mean * skewed + rng.normal(size=len(t))
    return mean, np.maximum(0, demand.round(1))          # demand cannot go below 0


def mape(y, f):
    """In %. A single actual of exactly 0 makes it infinite."""
    return np.inf if np.any(y == 0) else 100 * np.mean(abs(y - f) / y)


def smape(y, f):
    total = y + f
    return 100 * np.mean(np.where(total > 0, 2 * abs(y - f) / np.where(total > 0, total, 1), 0))


def mase(y, f, train):
    """MAE divided by the in-sample MAE of "same as one season ago"."""
    naive_mae = np.mean(abs(train[SEASON:] - train[:-SEASON]))
    return np.mean(abs(y - f)) / naive_mae


# --- compute ------------------------------------------------------------
mean, demand = simulate(np.random.default_rng(SEED))
train, actual, target = demand[:TRAIN], demand[TRAIN:], mean[TRAIN:]
forecast = BIAS * target

metrics = {"MAPE": mape, "sMAPE": smape, "MASE": lambda y, f: mase(y, f, train)}
now = {name: metric(actual, forecast) for name, metric in metrics.items()}
biases = np.linspace(0.3, 1.7, 141)
curves = {name: np.array([metric(actual, b * target) for b in biases]) for name, metric in metrics.items()}
best = {name: biases[c.argmin()] if np.isfinite(c).all() else np.nan for name, c in curves.items()}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), layout="constrained")
months = np.arange(TRAIN + TEST)
ahead = months[TRAIN:]
# dot area = this month's share of the MAPE (a zero actual gets a very large share)
percentage = np.where(actual > 0, abs(actual - forecast) / np.where(actual > 0, actual, 1), 50)
top.axvspan(TRAIN, TRAIN + TEST, color="k", alpha=0.05)
top.plot(months, demand, color="0.5", lw=1.2, label="actual demand")
top.plot(ahead, demand[ahead - SEASON], "--", color="C2", lw=1.4, label="seasonal naive (scale of MASE)")
top.plot(ahead, forecast, color="C0", lw=2.2, label="forecast = bias × true mean")
area = 10 + 900 * percentage / percentage.sum()
top.scatter(ahead, actual, s=area, color="C7", alpha=0.8, label="dot size = share of MAPE")
top.set(title=f"demand level {LEVEL}, bias factor {BIAS} (shaded: test period)", xlabel="month",
        ylabel="demand",
        xlim=(0, TRAIN + TEST), ylim=(0, 1.35 * demand.max()))
top.legend(loc="upper left", ncols=2)

for (name, curve), color in zip(curves.items(), ["C7", "C3", "C0"]):
    if np.isnan(best[name]):
        bottom.plot([], [], color=color, label=f"{name}: infinite, an actual is 0")
        continue
    bottom.plot(biases, curve / curve.min(), color=color, lw=2.2, label=f"{name} (best at {best[name]:.2f})")
    bottom.plot(best[name], 1, "o", color=color, ms=8)
bottom.axvline(1, ls="--", color="0.7", lw=1)
bottom.axvline(BIAS, ls=":", color="k", lw=1.2, label="your bias factor")
bottom.set(title="which forecast does each metric reward?", xlabel="forecast bias factor (1 = true mean)",
           ylabel="metric ÷ its own minimum", ylim=(0.97, 2))
bottom.legend()

for name, unit in [("MAPE", "%"), ("sMAPE", "%"), ("MASE", "")]:
    print(f"{name:<6} {now[name]:7.3f}{unit:<2} best bias factor {best[name]:.2f}")
print(f"months with zero demand in the test period: {np.sum(actual == 0)}")
plt.show()
