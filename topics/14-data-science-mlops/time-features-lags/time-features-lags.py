"""Time-based features: lags, rolling windows & cyclic encoding.

Turns an hourly demand series into a table of "what was known h hours earlier", fits a
linear regression on it, and forecasts two new weeks.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HORIZON = 1            # hours ahead, 1 to 168
HOUR = "number"        # none, number, sin-cos, sin-cos x3, one-hot
LATEST = True          # the 3 latest known values
DAY_AGO = False        # same hour, a day ago (the latest one that is known)
WEEK_AGO = False       # same hour, a week ago
ROLLING = False        # mean of the last 24 known hours
WEEKEND = False        # weekend yes/no
PEEK = False           # MISTAKE: rolling mean centred on the target hour
SEED = 17              # a city much like the one the page starts with

HORIZONS = [1, 3, 6, 12, 24, 48, 96, 168]
START, TEST, END = 24 * 14, 24 * 70, 24 * 84       # 8 weeks of training, 2 weeks of test
hours = np.arange(END)


def bump(h, centre, width):
    return np.exp(-((h - centre + 36) % 24 - 12)**2 / (2 * width**2))


def make_series(rng):
    """Two peaks on working days, one late hump at weekends, a slowly wandering level, noise."""
    h, weekend = hours % 24, hours // 24 % 7 >= 5
    shape = np.where(weekend, 11 * bump(h, 14, 4) + 5 * bump(h, 20, 2.5) - 6,
                     15 * bump(h, 8, 2) + 18 * bump(h, 19, 2.8) + 6 * bump(h, 13, 4) - 4)
    level = np.zeros(END)
    for t in range(1, END):
        level[t] = 0.985 * level[t - 1] + 0.9 * rng.normal()
    return 50 + shape + level + 1.2 * rng.normal(size=END)


def window_mean(first, last):
    """Mean of y[first], ..., y[last] for arrays of positions."""
    total = np.r_[0, np.cumsum(y)]
    last = np.minimum(last, END - 1)
    return (total[last + 1] - total[first]) / (last - first + 1)


def features(target, h, in_real_use=False):
    """One row per target hour. Every measured value is at least h hours older than the target."""
    cols = [np.ones(len(target))]
    if LATEST:
        cols += [y[target - h - i] for i in range(3)]
    if DAY_AGO:
        cols.append(y[target - 24 * int(np.ceil(h / 24))])
    if WEEK_AGO:
        cols.append(y[target - 168 * int(np.ceil(h / 168))])
    if ROLLING:
        cols.append(window_mean(target - h - 23, target - h))
    if PEEK:                                        # in real use only old values can fill this column
        cols.append(window_mean(target - h - 12, target - h) if in_real_use else window_mean(target - 6, target + 6))
    if WEEKEND:
        cols.append(target // 24 % 7 >= 5)
    h_day = target % 24
    if HOUR == "number":
        cols.append(h_day)
    if HOUR.startswith("sin-cos"):                  # position of the hand on a clock face
        for k in range(1, 4 if HOUR.endswith("x3") else 2):
            cols += [10 * np.sin(2 * np.pi * k * h_day / 24), 10 * np.cos(2 * np.pi * k * h_day / 24)]
    if HOUR == "one-hot":
        cols += [10.0 * (h_day == k) for k in range(1, 24)]
    return np.array(cols, float).T


def forecast(h):
    """Least squares on the training weeks (with a tiny ridge), then the two test weeks."""
    train, test = np.arange(START, TEST), np.arange(TEST, END)
    A = features(train, h)
    ridge = np.eye(A.shape[1])
    ridge[0, 0] = 0
    w = np.linalg.solve(A.T @ A + ridge, A.T @ y[train])
    return features(test, h) @ w, features(test, h, in_real_use=True) @ w


def error(prediction):
    return np.mean(abs(prediction - y[TEST:]))


# --- compute ------------------------------------------------------------
y = make_series(np.random.default_rng(SEED))
notebook, real = forecast(HORIZON)
curves = np.array([[error(p) for p in forecast(h)] for h in HORIZONS])
last_week = error(y[TEST - 168:END - 168])

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
show = slice(24 * 3, 24 * 10 + 1)
a.plot(np.arange(169) / 24, y[TEST:][show], color="0.4", label="what happened")
a.plot(np.arange(169) / 24, real[show], color="C0", label=f"forecast made {HORIZON} h earlier")
a.set(title="one week of the test period", ylabel="demand", xticks=np.arange(7) + 0.5,
      xticklabels=["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"], xlim=(0, 7),
      ylim=(y[TEST:][show].min() - 9, None))
a.legend(loc="lower left", ncols=2, frameon=True)

pos = np.arange(len(HORIZONS))
b.plot(pos, curves[:, 1], "o-", lw=2.5, label="your features" + (", in real use" if PEEK else ""))
if PEEK:
    b.plot(pos, curves[:, 0], "--", color="C7", label="your features, as the notebook reports it")
b.axhline(last_week, color="0.4", ls="--", label="copy last week")
b.set(title="error by forecast horizon", ylabel="mean absolute error", xticks=pos, xticklabels=[f"{h} h" for h in HORIZONS],
      ylim=(0, None))
b.legend(loc="lower right")

print(f"horizon {HORIZON} h, {features(np.array([TEST]), HORIZON).shape[1] - 1} columns")
print(f"mean error of the forecast   {error(real):.2f}")
if PEEK:
    print(f"error the notebook reports   {error(notebook):.2f}")
print(f"copying last week            {last_week:.2f}")
plt.show()
