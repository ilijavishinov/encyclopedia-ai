"""Prophet-style additive models.

Fits weekly sales as trend + yearly season + event. The trend may bend at 25
places, but a Laplace prior makes every bend costly, so most of them stay straight.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TAU = 0.05           # changepoint prior scale: small = stiff trend, large = flexible trend
FOURIER_ORDER = 6    # number of sine/cosine pairs for the yearly season
BEND = -0.5          # true change of the weekly slope in year 2.5
NOISE = 3.0
MODEL_EVENT = True   # does the model know the dates of the yearly sale?
SEED = 2

YEAR, TRAIN, TEST = 52, 208, 78
t = np.arange(TRAIN + TEST)
SALE_WEEKS = np.arange(6) * YEAR + [20, 24, 18, 26, 21, 23]     # the sale moves from year to year
CHANGEPOINTS = np.arange(1, 26) * 0.8 / 25                      # training period = [0, 1]
BENDS = slice(2, 2 + len(CHANGEPOINTS))

# --- data whose parts are known -----------------------------------------
true_trend = 50 + 0.35 * t + 0.25 * np.maximum(t - 60, 0) + BEND * np.maximum(t - 130, 0)
u = np.arange(YEAR) / YEAR
shape = (9 * np.exp(-((u - 0.93) / 0.05) ** 2) + 6 * np.sin(2 * np.pi * (u - 0.2))
         - 5 * np.exp(-((u - 0.58) / 0.06) ** 2))
true_season = shape - shape.mean()
y = true_trend + true_season[t % YEAR] + 25 * np.isin(t, SALE_WEEKS)
y = y + NOISE * np.random.default_rng(SEED).normal(size=len(t))


def design_matrix(t):
    x = t / TRAIN
    trend = [np.ones(len(t)), x] + [np.maximum(x - s, 0) for s in CHANGEPOINTS]
    waves = [f(2 * np.pi * n * t / YEAR) for n in range(1, FOURIER_ORDER + 1) for f in (np.cos, np.sin)]
    event = [np.isin(t, SALE_WEEKS).astype(float)] if MODEL_EVENT else []
    return np.column_stack(trend + waves + event)


def fit(X, y, rounds=60):
    """Most probable coefficients. |δ| has no smooth derivative, so use |δ| ≈ δ² / |previous δ| and repeat."""
    k = X.shape[1]
    beta, noise_variance = np.full(k, 0.1), 0.002
    for _ in range(rounds):
        penalty = np.full(k, 1 / 100)                # wide normal prior for season and event
        penalty[:2] = 1 / 25                         # ... and for the first level and slope
        penalty[BENDS] = 1 / (TAU * np.maximum(abs(beta[BENDS]), 1e-7))
        beta = np.linalg.solve(X.T @ X + noise_variance * np.diag(penalty), X.T @ y)
        noise_variance = max(1e-6, np.mean((y - X @ beta) ** 2))
    return beta, np.sqrt(noise_variance)


def simulate_futures(deltas, noise_sd, runs=400):
    """Future bends are as frequent and, on average, as strong as the past ones."""
    rng = np.random.default_rng(5)
    bend = rng.random((runs, TEST)) < len(CHANGEPOINTS) / TRAIN
    size = rng.laplace(0, abs(deltas).mean() / TRAIN, (runs, TEST))
    return np.cumsum(np.cumsum(bend * size, axis=1), axis=1) + noise_sd * rng.normal(size=(runs, TEST))


# --- compute ------------------------------------------------------------
scale = abs(y[:TRAIN]).max()                         # Prophet also scales y to about [-1, 1]
X = design_matrix(t)
beta, noise_sd = fit(X[:TRAIN], y[:TRAIN] / scale)
beta, noise_sd = beta * scale, noise_sd * scale
prediction, trend = X @ beta, X[:, :BENDS.stop] @ beta[:BENDS.stop]
waves = slice(BENDS.stop, BENDS.stop + 2 * FOURIER_ORDER)
season = X[:YEAR, waves] @ beta[waves]
low, high = np.quantile(simulate_futures(beta[BENDS], noise_sd), [0.1, 0.9], axis=0) + prediction[TRAIN:]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["bends", "season"]], figsize=(9, 6.5),
                             height_ratios=[1.6, 1], layout="constrained")
years = t / YEAR
ax["fit"].plot(years, y, "C0.", ms=4, label="weekly data")
ax["fit"].plot(years, prediction, "C1", lw=1.5, label="model: all parts")
ax["fit"].fill_between(years[TRAIN:], low, high, color="C1", alpha=0.2, label="80% interval")
ax["fit"].plot(years, trend, "C2", lw=2.4, label="estimated trend")
ax["fit"].plot(years, true_trend, "--", color="0.35", lw=1.2, label="true trend")
ax["fit"].axvline(TRAIN / YEAR, ls="--", color="0.5", lw=1)
ax["fit"].set(title=f"prior scale τ = {TAU}, Fourier order {FOURIER_ORDER}", xlabel="years", ylabel="weekly sales")
ax["fit"].legend(loc="upper left")
ax["bends"].bar(CHANGEPOINTS * 4, beta[BENDS] / TRAIN, 0.09, color="C2", label="estimate")
ax["bends"].plot([60 / YEAR, 130 / YEAR], [0.25, BEND], "o", color="0.35", label="truth")
ax["bends"].axhline(0, color="0.6", lw=0.8)
ax["bends"].set(title="change of the weekly slope at each changepoint", xlabel="years")
ax["bends"].legend(loc="upper right")
ax["season"].plot(u * 12, season, "C1", lw=2, label="estimate")
ax["season"].plot(u * 12, true_season, "--", color="0.35", label="truth")
ax["season"].set(title="yearly season", xlabel="month")
ax["season"].legend(loc="upper right")


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


future = y[TRAIN:]
last_year = y[TRAIN - YEAR + np.arange(TEST) % YEAR]
active = abs(beta[BENDS]) / scale > 0.02
print(f"training RMSE       {rmse(prediction[:TRAIN], y[:TRAIN]):.2f}")
print(f"forecast RMSE       {rmse(prediction[TRAIN:], future):.2f}   (repeat last year: {rmse(last_year, future):.2f})")
print(f"active bends        {active.sum()} of {len(CHANGEPOINTS)}")
print(f"sale effect         {f'{beta[-1]:.1f} (true 25)' if MODEL_EVENT else 'not modelled'}")
print(f"inside 80% interval {np.mean((future >= low) & (future <= high)):.0%}")
plt.show()
