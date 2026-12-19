"""Time series: AR, MA and ARIMA models.

Simulates an ARMA(2,1) series, measures its memory with the autocorrelation function,
checks whether it is stationary, and forecasts it with a 95% band.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PHI1 = 1.2         # weight of yesterday's value
PHI2 = -0.7        # weight of the value two steps back
THETA = 0.0        # weight of yesterday's shock (the MA term)
SIGMA = 1.0        # size of the random shocks
INTEGRATE = False  # True: plot the running sum, ARIMA(2,1,1)
FORECAST = True
SEED = 3

N, BURN, HORIZON, MAX_LAG = 300, 100, 40, 25


def simulate(rng):
    """x[t] = phi1 x[t-1] + phi2 x[t-2] + shock[t] + theta shock[t-1]; the first BURN values are dropped."""
    shock = SIGMA * rng.normal(size=N + BURN)
    x = np.zeros(N + BURN)
    for t in range(2, N + BURN):
        x[t] = PHI1 * x[t - 1] + PHI2 * x[t - 2] + shock[t] + THETA * shock[t - 1]
        x[t] = np.clip(x[t], -1e6, 1e6)   # outside the triangle the series explodes
    return x[BURN:], shock[BURN:]


def echo(n):
    """Psi weights: how much of one unit shock is still present 0, 1, 2, ... steps later."""
    psi = [1.0, PHI1 + THETA]
    while len(psi) < n:
        psi.append(PHI1 * psi[-1] + PHI2 * psi[-2])
    return np.array(psi)


def sample_acf(x):
    d = x - x.mean()
    return np.array([d[k:] @ d[:len(d) - k] for k in range(MAX_LAG + 1)]) / ((d @ d) or 1)


def theoretical_acf(terms=400):
    """Two values share the same old shocks: overlap of the echo with a shifted copy of itself."""
    psi = echo(terms)
    g = np.array([psi[k:] @ psi[:terms - k] for k in range(MAX_LAG + 1)])
    return g / g[0]


def forecast(x, shock, series):
    """Repeat the recursion with future shocks set to 0; the band adds up the shocks we cannot know."""
    path = [x[-2], x[-1]]
    for h in range(HORIZON):
        path.append(PHI1 * path[-1] + PHI2 * path[-2] + (THETA * shock[-1] if h == 0 else 0))
    mean, psi = np.array(path[2:]), echo(HORIZON)
    if INTEGRATE:   # add up the steps; a shock now shifts every later level
        mean, psi = series[-1] + np.cumsum(mean), np.cumsum(psi)
    return mean, 1.96 * SIGMA * np.sqrt(np.cumsum(psi**2))


# --- compute ------------------------------------------------------------
x, shock = simulate(np.random.default_rng(SEED))
series = np.cumsum(x) if INTEGRATE else x
stationary = PHI1 + PHI2 < 1 and PHI2 - PHI1 < 1 and abs(PHI2) < 1
acf = sample_acf(series)
discriminant = PHI1**2 + 4 * PHI2
complex_roots = discriminant < 0
period = 2 * np.pi / np.arccos(PHI1 / (2 * np.sqrt(-PHI2))) if complex_roots else None

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["series", "series"], ["acf", "triangle"]], figsize=(9, 7),
                             layout="constrained")
name = "ARIMA(2,1,1)" if INTEGRATE else "ARMA(2,1)"
verdict = "not stationary" if not stationary else "only its steps are stationary" if INTEGRATE else "stationary"
ax["series"].plot(series, lw=1.3, label="series")
if FORECAST and stationary:
    mean, half = forecast(x, shock, series)
    future = np.arange(N, N + HORIZON)
    ax["series"].fill_between(future, mean - half, mean + half, color="C1", alpha=0.2)
    ax["series"].plot([N - 1, *future], [series[-1], *mean], color="C1", lw=2, label="forecast ± 95% band")
ax["series"].set(title=f"{name} series: {verdict}", xlabel="t",
                 xlim=(0, N + HORIZON))
ax["series"].margins(y=0.2)
ax["series"].legend(loc="upper left", ncols=2)

band = 1.96 / np.sqrt(N)
lags = np.arange(MAX_LAG + 1)
ax["acf"].axhspan(-band, band, color="C2", alpha=0.2, label="±1.96/√n noise band")
ax["acf"].bar(lags, acf, 0.6)
if stationary and not INTEGRATE:
    ax["acf"].plot(lags, theoretical_acf(), "k.", label="theory")
ax["acf"].set(title="autocorrelation (ACF)", xlabel="lag k", ylim=(-1.05, 1.05))
ax["acf"].legend(loc="lower right")

edge = np.linspace(-2, 2, 100)
ax["triangle"].fill([-2, 2, 0], [-1, -1, 1], color="C2", alpha=0.15)
ax["triangle"].plot([-2, 2, 0, -2], [-1, -1, 1, -1], color="C2")
ax["triangle"].plot(edge, -edge**2 / 4, "--", color="C6")
ax["triangle"].text(0, -0.65, "complex roots (cycles)", ha="center", color="C6", fontsize=9)
ax["triangle"].plot(PHI1, PHI2, "o", ms=9, color="C0" if stationary else "C7")
ax["triangle"].set(title="stationary inside the triangle", xlabel="φ₁", ylabel="φ₂",
                   xlim=(-2.2, 2.2), ylim=(-1.2, 1.2))

print(f"series          {name}, {verdict}")
print(f"roots           {'complex' if complex_roots else 'real'}")
print(f"cycle period    {f'{period:.1f} steps' if complex_roots else '-'}")
print(f"lag-1 ACF       {acf[1]:.3f}", end="")
print(f"   theory {theoretical_acf()[1]:.3f}" if stationary and not INTEGRATE else "")
plt.show()
