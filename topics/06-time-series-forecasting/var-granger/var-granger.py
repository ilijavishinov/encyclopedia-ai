"""Vector autoregression & Granger causality.

Simulates two linked series (optionally with a hidden common driver), fits a
VAR by least squares, and tests whether the past of one helps to predict the other.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_distribution

# --- knobs (same as on the page) ---------------------------------------
X_TO_Y = 0.3          # true effect of yesterday's x on y
Y_TO_X = 0.0          # true effect of yesterday's y on x
HIDDEN = 0.0          # strength of a hidden driver z that reaches x first and y one step later
OWN_MEMORY = 0.5
N = 200               # number of observations
LAGS = 2              # lags in the fitted model
MEASURE_Z = False     # True: z is observed and included in the test
SEED = 3

rng = np.random.default_rng(SEED)


def simulate(warm_up=60):
    total = N + warm_up
    noise = rng.normal(size=(total, 3))
    x, y, z = np.zeros((3, total))
    for t in range(2, total):
        x[t] = OWN_MEMORY * x[t - 1] + Y_TO_X * y[t - 1] + HIDDEN * z[t - 1] + noise[t, 0]
        y[t] = OWN_MEMORY * y[t - 1] + X_TO_Y * x[t - 1] + HIDDEN * z[t - 2] + noise[t, 1]
        z[t] = 0.3 * z[t - 1] + noise[t, 2]
    return x[warm_up:], y[warm_up:], z[warm_up:]


def regress(target, sources):
    """Least squares of target[t] on a constant and the last LAGS values of every source series."""
    n = len(target)
    past = [s[LAGS - i:n - i] for s in sources for i in range(1, LAGS + 1)]
    X = np.column_stack([np.ones(n - LAGS), *past])
    weights = np.linalg.lstsq(X, target[LAGS:], rcond=None)[0]
    residual = target[LAGS:] - X @ weights
    return weights, residual @ residual, X.shape


def granger(target, source, others=()):
    """F-test: does the past of `source` reduce the error beyond the target's own past?"""
    weights, rss_with, (rows, columns) = regress(target, [target, source, *others])
    _, rss_without, _ = regress(target, [target, *others])
    F = (rss_without - rss_with) / LAGS / (rss_with / (rows - columns))
    return dict(F=F, p=f_distribution.sf(F, LAGS, rows - columns), gain=1 - np.sqrt(rss_with / rss_without), weights=weights)


def impulse_response(A, steps=12):
    """A[i] is the 2x2 weight matrix at lag i + 1. Returns the responses after 0..steps steps."""
    psi = [np.eye(2)]
    for h in range(1, steps + 1):
        psi.append(sum(A[i] @ psi[h - 1 - i] for i in range(min(h, len(A)))))
    return np.array(psi)


# --- compute ------------------------------------------------------------
x, y, z = simulate()
extra = [z] if MEASURE_Z else []
to_y, to_x = granger(y, x, extra), granger(x, y, extra)
wy, wx = to_y["weights"], to_x["weights"]             # order: constant, own lags, the other's lags
A = [np.array([[wx[1 + i], wx[1 + LAGS + i]], [wy[1 + LAGS + i], wy[1 + i]]]) for i in range(LAGS)]
estimated = impulse_response(A)
true = impulse_response([np.array([[OWN_MEMORY, Y_TO_X], [X_TO_Y, OWN_MEMORY]])])

runs = 200
found = np.zeros(2)
for _ in range(runs):                                 # how reliable is the test with this much data?
    a, b, c = simulate()
    extra = [c] if MEASURE_Z else []
    found += granger(b, a, extra)["p"] < 0.05, granger(a, b, extra)["p"] < 0.05

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["series", "series"], ["gain", "irf"]], figsize=(9, 6), layout="constrained")
show, shift = min(N, 120), 2.2 * (x.std() + y.std())
ax["series"].plot(x[:show] + shift, label="x (shifted up)")
ax["series"].plot(y[:show], label="y")
ax["series"].set(title=f"true links: x → y {X_TO_Y}, y → x {Y_TO_X}, hidden driver {HIDDEN}", xlabel="time", yticks=[])
ax["series"].legend(loc="upper right", ncols=2)
ax["series"].set_ylim(y[:show].min() - 1, x[:show].max() + shift + 2.5)

for row, (test, truth) in enumerate([(to_y, X_TO_Y), (to_x, Y_TO_X)]):
    significant = test["p"] < 0.05
    color = "0.7" if not significant else "C2" if truth else "C7"
    ax["gain"].barh(row, 100 * test["gain"], 0.5, color=color)
    verdict = ("found, and real" if truth else "found, but FALSE") if significant else "not found"
    ax["gain"].text(100 * test["gain"], row, f"  p = {test['p']:.3f}: {verdict}", va="center", fontsize=9)
ax["gain"].set_yticks([0, 1], ["x helps\npredict y", "y helps\npredict x"])
ax["gain"].set(title="Granger test", xlabel="forecast error shrinks by (%)", ylim=(1.6, -0.6))
ax["gain"].set_xlim(0, 220 * max(to_y["gain"], to_x["gain"], 0.01))

for (i, j), color, label in [((1, 0), "C1", "y after a shock to x"), ((0, 1), "C0", "x after a shock to y")]:
    ax["irf"].plot(estimated[:, i, j], color=color, label=label)
    ax["irf"].plot(true[:, i, j], "--", color=color, lw=1.2)
ax["irf"].axhline(0, color="0.6", lw=0.8)
ax["irf"].set(title="impulse response (dashed: truth)", xlabel="steps after a one-unit shock")
ax["irf"].legend()

for name, test, rate in [("x -> y", to_y, found[0]), ("y -> x", to_x, found[1])]:
    print(f"{name}   F = {test['F']:6.2f}   p = {test['p']:.4f}   error falls by {test['gain']:5.1%}   "
          f"found in {rate / runs:.0%} of {runs} new data sets")
plt.show()
