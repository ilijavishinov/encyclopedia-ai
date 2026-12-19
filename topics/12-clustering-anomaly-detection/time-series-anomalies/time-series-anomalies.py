"""Time-series anomaly detection: seasonal residuals & matrix profile.

Plants one anomaly in 20 days of hourly data and runs three detectors: global limits,
the residual after removing level and daily rhythm, and the matrix profile.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ANOMALY = "night"      # spike, night, shape, level, none
THRESHOLD = 5.0        # alarm when a score is above this
WINDOW = 24            # matrix profile: window length in hours
NOISE = 0.2
SEED = 1
DAYS, DAY = 20, 24
N, A0 = DAYS * DAY, 13 * DAY       # the anomaly sits on day 14


def daily(h):
    """Two rush hours."""
    return 1.6 * np.exp(-((h - 10) ** 2) / 8) + 1.2 * np.exp(-((h - 18) ** 2) / 6) - 0.5


def make_series(rng):
    """Returns the series and the first and last hour of the anomaly."""
    wander = np.zeros(N)
    for t in range(1, N):
        wander[t] = 0.97 * wander[t - 1] + rng.normal(0, 0.035)
    t = np.arange(N)
    x = 5 + wander + 0.0015 * t + daily(t % DAY) + rng.normal(0, NOISE, N)
    h = np.arange(DAY)
    if ANOMALY == "spike":
        x[A0 + 14] += 3.5
        return x, (A0 + 14, A0 + 14)
    if ANOMALY == "night":                        # ordinary value, wrong moment
        x[A0 + 1:A0 + 5] += 1.7
        return x, (A0 + 1, A0 + 4)
    if ANOMALY == "shape":                        # one broad hump instead of two rush hours
        x[A0:A0 + DAY] += 1.6 * np.exp(-((h - 14) ** 2) / 8) - 0.2 - 0.95 * daily(h)
        return x, (A0 + 4, A0 + 22)
    if ANOMALY == "level":
        x[A0:] += 1.6
        return x, (A0, A0 + 24)
    return x, None


def robust_score(v):
    centre = np.median(v)
    return (v - centre) / (1.4826 * np.median(abs(v - centre)))


def seasonal_residual(x, half=36):
    """Level = running median over three days; season = median of each hour of the day."""
    level = np.array([np.median(x[max(0, t - half):t + half + 1]) for t in range(N)])
    hour = np.arange(N) % DAY
    season = np.array([np.median((x - level)[hour == h]) for h in range(DAY)])
    expected = level + season[hour]
    return abs(robust_score(x - expected)), expected


def matrix_profile(x, m):
    """Distance from every window to its most similar non-overlapping window."""
    W = np.lib.stride_tricks.sliding_window_view(x, m)
    Z = (W - W.mean(1, keepdims=True)) / W.std(1, keepdims=True)
    distance = np.sqrt(np.maximum(0, 2 * m * (1 - Z @ Z.T / m)))     # from the correlation of the windows
    i = np.arange(len(W))
    distance[abs(i[:, None] - i) <= m // 2] = np.inf                 # a window always resembles itself
    return distance.min(1), distance.argmin(1), Z


# --- compute ------------------------------------------------------------
x, truth = make_series(np.random.default_rng(SEED))
profile, match, Z = matrix_profile(x, WINDOW)
residual_score, expected = seasonal_residual(x)
scores = {"global limits": abs(x - x.mean()) / x.std(), "seasonal residual": residual_score,
          "matrix profile": np.maximum(0, robust_score(profile))}


def verdict(name, s):
    alarms = np.flatnonzero(s > THRESHOLD)
    length = WINDOW if name == "matrix profile" else 1               # a window covers several hours
    inside = (alarms + length - 1 >= truth[0]) & (alarms <= truth[1]) if truth else np.zeros(len(alarms), bool)
    found = "nothing to find" if truth is None else "caught" if inside.any() else "missed"
    return f"{found}, {(~inside).sum()} false alarms, highest score {s.max():.1f}"


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(5, 1, figsize=(9, 10), height_ratios=[1.3, 1, 1, 1, 1.3], layout="constrained")
days = np.arange(N) / DAY
ax[0].plot(days, x, lw=1.3, label="series")
ax[0].plot(days, expected, color="C1", lw=1.2, label="expected: level + daily pattern")
ax[0].legend(loc="upper left", ncols=2)
ax[0].set_title(f"20 days of hourly data, anomaly: {ANOMALY}")
for a, (name, s) in zip(ax[1:4], scores.items()):
    a.plot(days[:len(s)], s, color="C6", lw=1.2)
    a.plot(days[:len(s)][s > THRESHOLD], s[s > THRESHOLD], "o", color="C7", ms=4)
    a.axhline(THRESHOLD, color="C7", ls="--", lw=1)
    a.set_title(f"{name}: {verdict(name, s)}")
for a in ax[:4]:
    a.set_xlim(0, DAYS)
    if truth:
        a.axvspan(truth[0] / DAY, (truth[1] + 1) / DAY, color="C2", alpha=0.25)
discord = profile.argmax()
ax[4].plot(Z[match[discord]], color="0.5", ls="--", label=f"best match, day {match[discord] / DAY:.1f}")
ax[4].plot(Z[discord], color="C7", label=f"discord, starts day {discord / DAY:.1f}")
ax[4].set(title="the window without a twin (normalised)", xlabel="hours from the start of the window")
ax[4].legend()

for name, s in scores.items():
    print(f"{name:<18} {verdict(name, s)}")
print(f"discord: window starting day {discord / DAY:.1f}, distance {profile[discord]:.2f} (typical {np.median(profile):.2f})")
plt.show()
