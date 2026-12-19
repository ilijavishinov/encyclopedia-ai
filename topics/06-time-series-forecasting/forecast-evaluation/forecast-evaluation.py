"""Forecast evaluation: backtesting & intervals.

Scores four simple forecasters with a rolling origin and with random K-fold, and
compares both scores with the error that the forecasters really make in the future.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SCHEME = "rolling"      # rolling (growing history), sliding (last 48 months), single (split), kfold (leaks!)
MODEL = "same month last year"   # any key of FORECASTERS: the one drawn in the top panel
ROUNDS = 10             # number of test rounds
HORIZON = 12            # months ahead
SEED = 13

N, SEASON, WINDOW = 120, 12, 48


def simulate(n, rng):
    """Wandering level + yearly season + noise."""
    t = np.arange(n)
    level = 30 + np.cumsum(0.05 + rng.normal(size=n))
    angle = 2 * np.pi * t / SEASON
    return level + 6 * np.sin(angle) + 2 * np.cos(2 * angle) + rng.normal(size=n)


# Every forecaster gets the series, the sorted training times, and the times to predict.
def last_value(y, train, times):
    position = np.searchsorted(train, times) - 1
    return y[train[np.maximum(position, 0)]]


def same_month_last_year(y, train, times):
    known, out = set(train.tolist()), []
    for t in times:
        years = [*range(t - SEASON, -1, -SEASON), *range(t + SEASON, len(y), SEASON)]  # latest past year first
        out.append(y[next(s for s in years if s in known)])
    return np.array(out)


def trend_and_month(y, train, times):
    """Least squares: one common slope plus one level per calendar month."""
    month = train % SEASON
    count = np.bincount(month, minlength=SEASON)
    mean_t = np.bincount(month, train, SEASON) / count
    mean_y = np.bincount(month, y[train], SEASON) / count
    dt, dy = train - mean_t[month], y[train] - mean_y[month]
    slope = dt @ dy / (dt @ dt)
    return mean_y[times % SEASON] + slope * (times - mean_t[times % SEASON])


def nearest_months(y, train, times):
    """Average of the two closest training months: great at filling gaps, useless for forecasting."""
    nearest = np.argsort(abs(times[:, None] - train), axis=1, kind="stable")[:, :2]
    return y[train[nearest]].mean(axis=1)


FORECASTERS = {"last value": last_value, "same month last year": same_month_last_year,
               "trend + month effects": trend_and_month, "average of the 2 nearest months": nearest_months}


def residuals(name, y, train):
    """Errors on the training data, from which most software computes its intervals."""
    if name == "last value":
        return np.diff(y[train])
    if name == "same month last year":
        return y[train[SEASON:]] - y[train[:-SEASON]]
    if name == "trend + month effects":
        return y[train] - trend_and_month(y, train, train)
    return y[train[1:-1]] - (y[train[:-2]] + y[train[2:]]) / 2


def test_rounds(rng):
    """List of (training times, test times)."""
    everything = np.arange(N)
    if SCHEME == "kfold":
        parts = np.array_split(rng.permutation(N), ROUNDS)
        return [(np.setdiff1d(everything, part), np.sort(part)) for part in parts]
    last = N - HORIZON
    origins = [last] if SCHEME == "single" else np.linspace(min(WINDOW, last), last, ROUNDS)
    return [(everything[max(0, o - WINDOW) if SCHEME == "sliding" else 0:o], np.arange(o, o + HORIZON))
            for o in np.unique(np.round(origins).astype(int))]


def scale(y):           # denominator of MASE: typical error of "same month last year"
    return np.mean(abs(y[SEASON:N] - y[:N - SEASON]))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
y = simulate(N, rng)
rounds = test_rounds(rng)
tested = {name: np.mean([abs(y[test] - f(y, train, test)).mean() for train, test in rounds]) / scale(y)
          for name, f in FORECASTERS.items()}

# the real thing: 300 new series, train on all 120 months, then wait and see
runs, future = 300, np.arange(N, N + HORIZON)
real = {name: np.zeros(HORIZON) for name in FORECASTERS}
covered = {name: np.zeros(HORIZON) for name in FORECASTERS}
for _ in range(runs):
    series = simulate(N + HORIZON, rng)
    for name, f in FORECASTERS.items():
        error = abs(series[future] - f(series, np.arange(N), future))
        width = 1.2816 * np.sqrt(np.mean(residuals(name, series, np.arange(N)) ** 2))     # promises 80%
        real[name] += error / scale(series) / runs
        covered[name] += (error <= width) / runs

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["y", "y"], ["rounds", "rounds"], ["bars", "horizon"]], figsize=(9, 8),
                             height_ratios=[1.2, 0.8, 1.4], layout="constrained")
train, test = rounds[len(rounds) // 2]
forecast = FORECASTERS[MODEL](y, train, test)
ax["y"].plot(y, color="0.8", lw=1.2)
ax["y"].plot(train, y[train], "C0.", ms=4, label="training data")
ax["y"].plot(test, y[test], "k.", ms=6, label="hidden truth")
ax["y"].plot(test, forecast, "C1o" if SCHEME == "kfold" else "C1", ms=4, lw=2.2, label=f"forecast: {MODEL}")
ax["y"].set_title("one test round")
ax["y"].legend(loc="upper left", ncols=3)
ax["y"].set_ylim(y.min() - 2, y.max() + 8)
for row, (train, test) in enumerate(rounds):
    ax["rounds"].barh(np.full(len(train), row), 1, left=train, color="C0", height=0.7)
    ax["rounds"].barh(np.full(len(test), row), 1, left=test, color="C1", height=0.7)
ax["rounds"].set(title=f"all rounds, scheme: {SCHEME} (blue: train, orange: test)", xlabel="month", yticks=[])
ax["rounds"].invert_yaxis()
ax["rounds"].grid(False)

colors, x = ["C6", "C2", "C3", "C4"], np.arange(4)
ax["bars"].bar(x - 0.2, tested.values(), 0.38, color=colors)
ax["bars"].bar(x + 0.2, [e.mean() for e in real.values()], 0.38, color="0.4", label="real future error")
ax["bars"].axhline(1, ls="--", color="0.6", lw=1)
ax["bars"].set_xticks(x, ["last\nvalue", "last\nyear", "trend +\nmonth", "nearest\n2 months"])
ax["bars"].set(title="MASE: measured in this test vs. reality", ylim=(0, 2.6))
ax["bars"].legend(loc="upper left")
for (name, e), color in zip(real.items(), colors):
    ax["horizon"].plot(np.arange(1, HORIZON + 1), e, "o-", ms=3, color=color, label=name)
ax["horizon"].set(title="real future error by horizon", xlabel="months ahead", ylabel="MASE", ylim=(0, None))

print(f"{'':<34}tested   real   real coverage of the 80% interval")
for name in FORECASTERS:
    print(f"{name:<34}{tested[name]:5.2f}  {real[name].mean():5.2f}   {covered[name].mean():5.0%}")
print(f"this test prefers:  {min(tested, key=tested.get)}")
print(f"really best:        {min(real, key=lambda name: real[name].mean())}")
plt.show()
