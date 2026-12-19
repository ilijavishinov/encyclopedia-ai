"""Seasonal decomposition (STL).

Splits a monthly series into trend, season and remainder with loess smoothers,
following Cleveland et al. (1990), and compares the parts with the known truth.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "stl"         # stl, robust (STL with outlier weights), classical
SEASONAL_WINDOW = 9    # years, odd
TREND_WINDOW = 23      # months, odd
SEASON_CHANGE = 0.6    # how much the seasonal pattern changes around year 6
OUTLIER = 0            # size of the 4 outliers
NOISE = 1.0
SEED = 3

N, M = 144, 12         # 12 years of monthly data
t = np.arange(N)

# --- the data: every part is known ---------------------------------------
early = np.array([-4, -5, -1, 1, 2, 4, 7, 6, 2, -2, -5, -5])
late = np.array([6, 3, 0, -2, -4, -5, -3, -2, 0, 1, 2, 4])
share = SEASON_CHANGE / (1 + np.exp(-(t - 72) / 7))
true_trend = 40 + 0.16 * t + 7 * np.sin(t / 24)
true_season = (1 - share) * early[t % M] + share * late[t % M]
y = true_trend + true_season + NOISE * np.random.default_rng(SEED).normal(size=N)
y[[30, 59, 83, 110]] += OUTLIER * np.array([1, -1, 1, 1])


def loess(values, weights, window, positions):
    """At each position fit a weighted straight line to the nearest points; return its height there."""
    n, x = len(values), np.arange(len(values))
    out = np.empty(len(positions))
    for k, p in enumerate(positions):
        distance = abs(x - p)
        width = np.sort(distance)[min(window, n) - 1] + max(0, window - n) / 2
        w = weights * np.clip(1 - (distance / (1.001 * width)) ** 3, 0, None) ** 3
        if w.sum() < 1e-9:                       # all neighbours were declared outliers
            out[k] = values[int(np.clip(round(p), 0, n - 1))]
            continue
        centre = w @ x / w.sum()
        spread = w @ (x - centre) ** 2
        slope = w @ ((x - centre) * values) / spread if spread > 1e-9 else 0
        out[k] = w @ values / w.sum() + slope * (p - centre)
    return out


def moving_average(x, k):
    return np.convolve(x, np.ones(k) / k, "valid")


def stl(y, robust):
    trend, weights = np.zeros(N), np.ones(N)
    for _ in range(10 if robust else 1):
        for _ in range(2 if robust else 5):
            # 1. smooth each calendar month on its own, one year beyond both ends
            cycle = np.empty(N + 2 * M)
            for m in range(M):
                month = (y - trend)[m::M]
                cycle[m::M] = loess(month, weights[m::M], SEASONAL_WINDOW, np.arange(-1, len(month) + 1))
            # 2. take out what is slow in it, so the season cannot steal from the trend
            slow = moving_average(moving_average(moving_average(cycle, M), M), 3)
            season = cycle[M:-M] - loess(slow, np.ones(N), M + 1, t)
            # 3. the trend is the smoothed, seasonally adjusted series
            trend = loess(y - season, weights, TREND_WINDOW, t)
        if robust:                               # points with a huge remainder lose their vote
            r = abs(y - trend - season)
            weights = np.clip(1 - (r / (6 * np.median(r))) ** 2, 0, None) ** 2
    return trend, season, weights


def classical(y):
    """Centred 12-month average, then one fixed mean per calendar month."""
    kernel = np.r_[0.5, np.ones(M - 1), 0.5] / M
    trend = np.r_[np.full(6, np.nan), np.convolve(y, kernel, "valid"), np.full(6, np.nan)]
    month = np.array([np.nanmean((y - trend)[m::M]) for m in range(M)])
    return trend, (month - month.mean())[t % M], np.ones(N)


# --- compute ------------------------------------------------------------
trend, season, weights = classical(y) if METHOD == "classical" else stl(y, METHOD == "robust")
remainder = y - trend - season

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(9, 8.5), height_ratios=[1.6, 1.1, 0.9, 1.4], layout="constrained")
year = (t + 0.5) / 12
truth = dict(ls="--", color="0.35", lw=1.2, label="truth")
ax[0].plot(year, y, lw=1.1, label="data")
ax[0].plot(year, trend, lw=2.4, label="estimated trend")
ax[0].plot(year, true_trend, **truth)
ax[1].plot(year, season, color="C2", label="estimated season")
ax[1].plot(year, true_season, **truth)
ignored = weights < 0.05
ax[2].bar(year, remainder, 0.06, color=np.where(ignored, "C7", "C6"), label="remainder (red: ignored as outlier)")
ax[2].set_xlabel("years")
for m in range(M):                               # cycle-subseries plot: one block per calendar month
    x = m + np.linspace(0.1, 0.9, N // M)
    ax[3].plot(x, (y - trend)[m::M], "C0.", ms=4)
    ax[3].plot(x, season[m::M], "C2", lw=2)
ax[3].set(title="cycle-subseries: each calendar month across the years (dots: data minus trend)", xlim=(0, 12))
ax[3].set_xticks(np.arange(12) + 0.5, "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
for a in ax[:3]:
    a.legend(loc="upper left", ncols=3)
    a.set_xlim(0, 12)
    a.margins(y=0.25)

ok = ~np.isnan(trend)
strength = max(0, 1 - remainder[ok].var() / (remainder + season)[ok].var())
print(f"method                   {METHOD}")
print(f"trend error (RMS)        {np.sqrt(np.nanmean((trend - true_trend) ** 2)):.2f}")
print(f"season error (RMS)       {np.sqrt(np.mean((season - true_season) ** 2)):.2f}")
print(f"remainder sd             {remainder[ok].std():.2f}")
print(f"strength of seasonality  {strength:.2f}")
print(f"points ignored           {ignored.sum()}")
plt.show()
