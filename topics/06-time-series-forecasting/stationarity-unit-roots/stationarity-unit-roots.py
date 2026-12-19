"""Stationarity, differencing & unit-root tests.

Simulates a series that may or may not have a unit root, runs the ADF and KPSS
tests written from scratch, and measures how often each test rejects.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PHI = 1.0         # memory of the series: 1 = unit root (random walk)
SLOPE = 0.0       # slope / drift per step
N = 200           # series length
DIFFERENCES = 0   # 0, 1 or 2
TREND = False     # should the tests allow for a linear trend?
LAGS = 1          # lagged differences in the ADF regression
SEED = 8

rng = np.random.default_rng(SEED)


def simulate(phi, slope, n):
    """A straight line plus a deviation u that keeps a share phi of itself each step."""
    noise, u = rng.normal(size=n), np.zeros(n)
    for t in range(n):
        u[t] = phi * (u[t - 1] if t else 0) + noise[t]
    return slope * np.arange(n) + u


def adf(y, trend, lags):
    """t-ratio of the current level when it is used to predict the next step."""
    step = np.diff(y)
    target = step[lags:]
    columns = [y[lags:-1] - y.mean(), np.ones(len(target))]
    if trend:
        columns.append(np.arange(len(target)) / len(y) - 0.5)
    columns += [step[lags - i:-i] for i in range(1, lags + 1)]
    X = np.column_stack(columns)
    inverse = np.linalg.inv(X.T @ X)
    beta = inverse @ X.T @ target
    residual = target - X @ beta
    variance = residual @ residual / (len(target) - X.shape[1])
    return beta[0] / np.sqrt(variance * inverse[0, 0])


def kpss(y, trend):
    """Size of the running sum of deviations, relative to the long-run variance."""
    n, t = len(y), np.arange(len(y))
    e = y - np.polyval(np.polyfit(t, y, int(trend)), t)
    bandwidth = int(4 * (n / 100) ** 0.25)
    long_run = e @ e + sum(2 * (1 - j / (bandwidth + 1)) * (e[j:] @ e[:-j]) for j in range(1, bandwidth + 1))
    return np.sum(np.cumsum(e) ** 2) / (n * long_run)


def adf_cutoff(n, trend):     # 5% critical value, MacKinnon (2010)
    return -3.41049 - 4.3904 / n - 9.036 / n**2 if trend else -2.86154 - 2.8903 / n - 4.234 / n**2


KPSS_CUTOFF = 0.146 if TREND else 0.463


def rejection_rates(phi, runs=200):
    hits = np.zeros(2)
    for _ in range(runs):
        y = np.diff(simulate(phi, SLOPE, N), DIFFERENCES)
        hits += adf(y, TREND, LAGS) < adf_cutoff(len(y), TREND), kpss(y, TREND) > KPSS_CUTOFF
    return hits / runs


# --- compute ------------------------------------------------------------
y = np.diff(simulate(PHI, SLOPE, N), DIFFERENCES)
t = np.arange(DIFFERENCES, N)


def deviation_variance(t):    # Var(u) after t + 1 steps
    t = np.maximum(t + 1, 0)
    return t.astype(float) if PHI == 1 else (1 - PHI ** (2 * t)) / (1 - PHI**2)


g = PHI - 1
mean = [SLOPE * t, np.full(len(t), SLOPE), np.zeros(len(t))][DIFFERENCES]
variance = [deviation_variance(t), g**2 * deviation_variance(t - 1) + 1,
            g**4 * deviation_variance(t - 2) + (g - 1) ** 2 + 1][DIFFERENCES]
sd = np.sqrt(variance)

tau, eta, cutoff = adf(y, TREND, LAGS), kpss(y, TREND), adf_cutoff(len(y), TREND)
null = np.array([adf(simulate(1, 0, 150), TREND, 0) for _ in range(3000)])
memories = [0.5, 0.7, 0.8, 0.86, 0.9, 0.93, 0.96, 0.98, 1.0]
rates = np.array([rejection_rates(phi) for phi in memories])
here = rejection_rates(PHI)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["y", "y"], ["null", "power"]], figsize=(9, 6.5), layout="constrained")
ax["y"].fill_between(t, mean - 2 * sd, mean + 2 * sd, color="C3", alpha=0.2, label="95% of such series (±2 sd)")
ax["y"].plot(t, mean, "--", color="0.4", lw=1.2, label="expected value")
ax["y"].plot(t, y, label=["the series y", "its steps Δy", "steps of the steps Δ²y"][DIFFERENCES])
ax["y"].set(title=f"memory φ = {PHI}, slope = {SLOPE}, differenced {DIFFERENCES}×", xlabel="time t")
ax["y"].legend(loc="upper left", ncols=3)

_, edges, bars = ax["null"].hist(null, np.linspace(-6, 3, 46), density=True, color="C6", rwidth=0.92)
for edge, bar in zip(edges, bars):
    if edge < cutoff:
        bar.set_facecolor("C7")
z = np.linspace(-6, 3, 200)
ax["null"].plot(z, np.exp(-z**2 / 2) / np.sqrt(2 * np.pi), "--", color="0.4", label="normal curve (wrong!)")
ax["null"].axvline(np.clip(tau, -6, 3), color="k", lw=2, label=f"this series: τ = {tau:.2f}")
ax["null"].set(title="ADF statistic when there is a unit root (red: reject)", xlabel="τ")
ax["null"].legend(loc="upper right")

ax["power"].plot(memories, rates[:, 0], "o-", ms=4, label="ADF: “no unit root”")
ax["power"].plot(memories, rates[:, 1], "o-", ms=4, label="KPSS: “not stationary”")
ax["power"].axhline(0.05, ls="--", color="0.5", lw=1)
ax["power"].set(title=f"how often each test rejects (n = {N})", xlabel="true memory φ", ylim=(0, 1.04))
ax["power"].legend(loc="center left")

print(f"ADF   τ = {tau:6.2f}   5% cut-off {cutoff:.2f}   {'reject unit root' if tau < cutoff else 'keep unit root'}")
print(f"KPSS  η = {eta:6.3f}   5% cut-off {KPSS_CUTOFF}   {'reject' if eta > KPSS_CUTOFF else 'keep'} stationarity")
print(f"variance of the plotted series   {y.var():.2f}")
print(f"lag-1 autocorrelation            {np.corrcoef(y[1:], y[:-1])[0, 1]:.2f}")
print(f"in 200 reruns: ADF rejects {here[0]:.0%}, KPSS rejects {here[1]:.0%}")
plt.show()
