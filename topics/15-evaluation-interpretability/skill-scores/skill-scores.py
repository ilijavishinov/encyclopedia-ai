"""Skill scores: is the forecast better than an effortless one?

Simulates a monthly series, fits a small forecasting model on the first 12 years, and
compares its squared error with three baselines at horizons of 1 to 12 months.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PERSISTENCE = 0.95        # AR coefficient of the slowly wandering level, 0 to 0.99
SEASONAL_AMPLITUDE = 1.5
HORIZON = 1               # months ahead (top plot and readouts), 1 to 12
BASELINE = "persistence"  # shown in the top plot: climatology, persistence, seasonal naive
SEED = 3

N_TRAIN, N_MONTHS, YEAR = 144, 432, 12
HORIZONS = np.arange(1, 13)
COLORS = {"model": "C0", "persistence": "C1", "seasonal naive": "C2", "climatology": "C3"}


def simulate(rng):
    """Level with memory (an AR(1) process with variance 1) + yearly cycle + independent noise."""
    level, previous = np.zeros(N_MONTHS), 0.0
    for t in range(N_MONTHS):
        previous = PERSISTENCE * previous + np.sqrt(1 - PERSISTENCE**2) * rng.normal()
        level[t] = previous
    cycle = SEASONAL_AMPLITUDE * np.sin(2 * np.pi * np.arange(N_MONTHS) / YEAR)
    return 10 + cycle + level + 0.4 * rng.normal(size=N_MONTHS)


def fit(train):
    """Two ingredients: the average of each calendar month, and how fast deviations from it fade."""
    month_mean = np.array([train[m::YEAR].mean() for m in range(YEAR)])
    d = train - month_mean[np.arange(len(train)) % YEAR]
    phi = d[1:] @ d[:-1] / (d[:-1] @ d[:-1])     # least-squares slope of today on yesterday
    return month_mean, phi


def forecasts(t, h):
    """All forecasts for the months t. Each one uses only data up to month t - h."""
    normal = month_mean[t % YEAR]
    deviation_now = y[t - h] - month_mean[(t - h) % YEAR]
    same_month_before = t - YEAR * int(np.ceil(h / YEAR))
    return {"model": normal + phi**h * deviation_now,
            "climatology": normal,
            "persistence": y[t - h],
            "seasonal naive": y[same_month_before]}


def skill(method, reference):
    """Share of the reference's squared error that the method removes, for every horizon."""
    return 1 - mse[method] / mse[reference]


# --- compute ------------------------------------------------------------
y = simulate(np.random.default_rng(SEED))
month_mean, phi = fit(y[:N_TRAIN])               # the test period is never used for fitting
test = np.arange(N_TRAIN, N_MONTHS)
by_horizon = [forecasts(test, h) for h in HORIZONS]
mse = {name: np.array([np.mean((y[test] - f[name]) ** 2) for f in by_horizon]) for name in COLORS}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
shown = test[:96]
f = forecasts(shown, HORIZON)
top.plot(shown, y[shown], ".-", color="0.45", lw=0.6, ms=5, label="observed")
top.plot(shown, f[BASELINE], "--", color=COLORS[BASELINE], lw=1.5, label=BASELINE)
top.plot(shown, f["model"], color="C0", lw=2, label=f"model (month means + AR(1), fitted φ = {phi:.2f})")
top.set(title=f"forecasts made {HORIZON} month(s) ahead", xlabel="month t (test period)", ylabel="y")
top.margins(y=0.2)
top.legend(loc="upper left", ncols=3)

for reference in ["climatology", "persistence", "seasonal naive"]:
    bottom.plot(HORIZONS, skill("model", reference), "o-", ms=4, lw=2, color=COLORS[reference],
                label=f"model vs {reference}")
bottom.plot(HORIZONS, skill("persistence", "climatology"), "--", color="C6",
            label="persistence vs climatology")
bottom.axhline(0, color="k", lw=1)
bottom.axvline(HORIZON, color="0.5", ls=":")
bottom.set(title="skill score: 1 = perfect, 0 = no better than the baseline (below −1 not shown)",
           xlabel="forecast horizon h (months)", ylabel="1 − MSE / MSE of the baseline",
           xticks=HORIZONS, ylim=(-1, 1.2))
bottom.legend(loc="upper center", ncols=4)

print(f"true φ {PERSISTENCE}, fitted φ {phi:.2f}; horizon h = {HORIZON}")
print(f"{'MSE of the model':<22}{mse['model'][HORIZON - 1]:.3f}")
for reference in ["climatology", "persistence", "seasonal naive"]:
    print(f"{'MSE of ' + reference:<22}{mse[reference][HORIZON - 1]:.3f}"
          f"   skill of the model {skill('model', reference)[HORIZON - 1]:4.0%}")
plt.show()
