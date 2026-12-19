"""ACF & PACF: reading a series' memory.

Simulates a time series, computes its autocorrelation and partial
autocorrelation from scratch, and shows what the two numbers mean at one lag.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROCESS = "AR(1)"  # any key of PROCESSES
LAG = 3            # lag shown in the two scatter plots
N = 300            # length of the series
SEED = 5
MAX_LAG = 24

PROCESSES = {      # name: (AR coefficients, MA coefficients)
    "AR(1)": ([0.8], []),
    "AR(2)": ([1.2, -0.7], []),
    "MA(1)": ([], [0.9]),
    "MA(3)": ([], [0.8, 0.6, 0.6]),
    "ARMA(1,1)": ([0.8], [0.7]),
    "seasonal": ([0] * 11 + [0.8], []),
    "random walk": ([1.0], []),
    "white noise": ([], []),
}


def simulate(ar, ma, n, rng, burn=200):
    """x[t] = sum(ar * past x) + noise[t] + sum(ma * past noise)."""
    noise = rng.normal(size=n + burn)
    x = np.zeros(n + burn)
    for t in range(n + burn):
        x[t] = noise[t]
        x[t] += sum(a * x[t - i] for i, a in enumerate(ar, 1) if t >= i)
        x[t] += sum(m * noise[t - i] for i, m in enumerate(ma, 1) if t >= i)
    return x[burn:]


def sample_acf(x, max_lag):
    d = x - x.mean()
    return np.array([d[k:] @ d[:len(d) - k] for k in range(max_lag + 1)]) / (d @ d)


def theoretical_acf(ar, ma, max_lag, terms=600):
    """Feed one unit shock through the process; the ACF is the overlap of its echo with itself."""
    shock = np.r_[1.0, ma, np.zeros(terms)]
    echo = np.zeros(terms)
    for j in range(terms):
        echo[j] = shock[j] + sum(a * echo[j - i] for i, a in enumerate(ar, 1) if j >= i)
    g = np.array([echo[k:] @ echo[:terms - k] for k in range(max_lag + 1)])
    return g / g[0]


def durbin_levinson(r):
    """PACF from the ACF. Also returns the AR(k) coefficients for every k."""
    phi, pacf, fits = np.array([]), [1.0], [np.array([])]
    for k in range(1, len(r)):
        unexplained = r[k] - phi @ r[1:k][::-1]
        remaining_variance = 1 - phi @ r[1:k]
        new = unexplained / remaining_variance
        phi = np.r_[phi - new * phi[::-1], new]
        pacf.append(new)
        fits.append(phi)
    return np.array(pacf), fits


# --- compute ------------------------------------------------------------
ar, ma = PROCESSES[PROCESS]
burn = 0 if PROCESS == "random walk" else 200
x = simulate(ar, ma, N, np.random.default_rng(SEED), burn)
d = x - x.mean()
acf = sample_acf(x, MAX_LAG)
pacf, fits = durbin_levinson(acf)
band = 1.96 / np.sqrt(N)

# what is left at both ends after predicting them from the values in between
phi = fits[LAG - 1]
early, late = d[:N - LAG].copy(), d[LAG:].copy()
for j, p in enumerate(phi, 1):
    late -= p * d[LAG - j:N - j]
    early -= p * d[j:N - LAG + j]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["series", "series"], ["acf", "pacf"], ["raw", "left"]],
                             figsize=(9, 8), height_ratios=[1, 1.2, 1.5], layout="constrained")
show = min(N, 200)
ax["series"].plot(x[:show], label="series")
ax["series"].plot(np.arange(show) + LAG, x[:show], lw=1, alpha=0.8, label=f"copy delayed by {LAG}")
ax["series"].set(title=PROCESS, xlabel="time t", xlim=(0, show))
ax["series"].legend(loc="upper right", ncols=2)

lags = np.arange(1, MAX_LAG + 1)
stationary = PROCESS != "random walk"
theory = theoretical_acf(ar, ma, MAX_LAG) if stationary else None
theory_pacf = durbin_levinson(theory)[0] if stationary else None
for key, values, truth, color in [("acf", acf, theory, "C0"), ("pacf", pacf, theory_pacf, "C2")]:
    ax[key].axhspan(-band, band, color="C3", alpha=0.2, label="±1.96/√n noise band")
    ax[key].bar(lags, values[1:], 0.62, color=color)
    if truth is not None:
        ax[key].plot(lags, truth[1:], "k.", ms=5, label="theory")
    ax[key].axvspan(LAG - 0.5, LAG + 0.5, color="k", alpha=0.08)
    ax[key].set(title=key.upper(), xlabel="lag k", ylim=(-1.05, 1.05))
ax["acf"].legend(loc="lower right")

for key, a, b, slope, color, name in [("raw", d[:N - LAG], d[LAG:], acf[LAG], "C0", "raw pairs: slope = ACF"),
                                      ("left", early, late, pacf[LAG], "C2", "leftovers: slope = PACF")]:
    edge = 1.05 * max(abs(a).max(), abs(b).max())
    ax[key].scatter(a, b, s=10, alpha=0.5, color=color)
    ax[key].plot([-edge, edge], [-slope * edge, slope * edge], "k")
    ax[key].set(title=f"{name}({LAG}) = {slope:.2f}", xlabel=f"value {LAG} steps earlier", ylabel="value now")

print(f"process             {PROCESS}, n = {N}")
print(f"{f'ACF({LAG})':<20}{acf[LAG]:.3f}" + (f"   theory {theory[LAG]:.3f}" if stationary else ""))
print(f"{f'PACF({LAG})':<20}{pacf[LAG]:.3f}" + (f"   theory {theory_pacf[LAG]:.3f}" if stationary else ""))
print(f"ACF outside band    {(abs(acf[1:]) > band).sum()} of {MAX_LAG} bars")
print(f"PACF outside band   {(abs(pacf[1:]) > band).sum()} of {MAX_LAG} bars")
plt.show()
