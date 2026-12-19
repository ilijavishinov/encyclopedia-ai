"""ARIMA & SARIMA: the Box-Jenkins recipe.

Fits a seasonal ARIMA model to the classic airline passenger data by least
squares on the one-step errors, then forecasts two years that it has not seen.
"""
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
p = 0                    # past values
d = 1                    # differences from month to month
q = 1                    # past errors
P = 0                    # p, d and q once more, one season (12 months) apart
D = 1
Q = 1
LOG = True               # model the logarithm of the series
SEARCH = False           # True: ignore p, q, P, Q above and pick the best of 36 models by AICc

PASSENGERS = np.array([  # thousands per month, 1949 to 1960 (Box & Jenkins, series G)
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432])
TRAIN, HORIZON, SEASON = 120, 24, 12
y = np.log(PASSENGERS) if LOG else PASSENGERS.astype(float)


def seasonal(c):
    """The polynomial 1 + c B^12, where B means "one month earlier"."""
    return np.r_[1.0, np.zeros(SEASON - 1), c]


def stable(u):
    """Map free numbers to AR(1) or AR(2) coefficients that never explode."""
    r = np.tanh(u)
    return r if len(r) < 2 else np.array([r[0] * (1 - r[1]), r[1]])


def polynomials(u, order):
    p, q, P, Q = order
    ar, ma, sar, sma = np.split(u, np.cumsum([p, q, P]))
    phi = poly.polymul(np.r_[1, -stable(ar)], seasonal(-np.tanh(sar[0])) if P else [1])
    theta = poly.polymul(np.r_[1, -stable(ma)], seasonal(np.tanh(sma[0])) if Q else [1])
    return phi, theta


def fit(order):
    difference = poly.polymul(poly.polypow([1, -1], d), seasonal(-1) if D else [1])
    w = np.convolve(y[:TRAIN], difference, "valid")       # the differenced series
    constant = w.mean() if d + D < 2 else 0.0

    def one_step_errors(u):                               # solve phi(B) w = theta(B) e for e
        phi, theta = polynomials(u, order)
        return lfilter(phi, theta, w - constant)

    u = np.zeros(sum(order))
    if len(u):
        u = minimize(lambda u: np.sum(one_step_errors(u) ** 2), u + 0.1, method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-12, maxiter=3000)).x
    e, n = one_step_errors(u), len(w)
    k = sum(order) + 1 + (d + D < 2)
    aicc = n * np.log(np.mean(e**2)) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    return dict(order=order, polys=polynomials(u, order), difference=difference, constant=constant, w=w, e=e, aicc=aicc)


def forecast(model):
    phi, theta = model["polys"]
    full = poly.polymul(phi, model["difference"])         # AR part including the differences
    past, errors = list(y[:TRAIN]), list(model["e"]) + [0.0] * HORIZON
    for h in range(HORIZON):                              # future errors are unknown, so use 0
        value = model["constant"] * phi.sum() - sum(c * past[-i] for i, c in enumerate(full) if i)
        position = len(model["e"]) + h
        past.append(value + sum(c * errors[position - j] for j, c in enumerate(theta) if j))
    shock = np.r_[1.0, np.zeros(HORIZON - 1)]
    echo = lfilter(theta, full, shock)                    # how strongly a shock is still felt later
    sd = np.sqrt(np.mean(model["e"] ** 2) * np.cumsum(echo**2))
    centre, back = np.array(past[TRAIN:]), np.exp if LOG else (lambda v: v)
    return back(centre), back(centre - 1.96 * sd), back(centre + 1.96 * sd)


def acf(x, lags=24):
    x = x - x.mean()
    return np.array([x[k:] @ x[:-k] for k in range(1, lags + 1)]) / (x @ x)


# --- compute ------------------------------------------------------------
test = PASSENGERS[TRAIN:]
if SEARCH:
    grid = [(a, b, A, B) for a in range(3) for b in range(3) for A in range(2) for B in range(2)]
    models = sorted((fit(o) for o in grid), key=lambda m: m["aicc"])
    for m in models[:5]:
        a, b, A, B = m["order"]
        error = np.mean(abs(forecast(m)[0] - test) / test)
        print(f"({a},{d},{b})({A},{D},{B})   AICc - best = {m['aicc'] - models[0]['aicc']:5.2f}   test MAPE {error:.1%}")
    model = models[0]
else:
    model = fit((p, q, P, Q))
centre, low, high = forecast(model)
a, b, A, B = model["order"]
name = f"SARIMA({a},{d},{b})({A},{D},{B})₁₂"

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["y", "y"], ["w", "acf"]], figsize=(9, 6.5), height_ratios=[1.4, 1], layout="constrained")
year = 1949 + np.arange(len(PASSENGERS)) / 12
ax["y"].plot(year, PASSENGERS, label="airline passengers")
ax["y"].plot(year[TRAIN:], centre, lw=2.2, label=f"{name} forecast")
ax["y"].fill_between(year[TRAIN:], low, high, color="C1", alpha=0.2, label="95% interval")
ax["y"].axvline(year[TRAIN] - 0.04, ls="--", color="0.5", lw=1)
ax["y"].set(title="fit on 1949-1958, tested on 1959-1960", ylabel="thousands", ylim=(0, 900))
ax["y"].legend(loc="upper left")
ax["w"].plot(year[TRAIN - len(model["w"]):TRAIN], model["w"], color="C6", lw=1.3)
ax["w"].set(title="after differencing: what the AR and MA terms see", xlabel="year")
band, lags = 1.96 / np.sqrt(len(model["e"])), np.arange(1, 25)
ax["acf"].axhspan(-band, band, color="C3", alpha=0.2)
ax["acf"].bar(lags - 0.2, acf(model["w"]), 0.4, color="C6", label="before AR/MA")
ax["acf"].bar(lags + 0.2, acf(model["e"]), 0.4, color="C0", label="fit errors")
ax["acf"].set(title="autocorrelation", xlabel="lag (months)", ylim=(-1, 1))
ax["acf"].legend(loc="upper right")

phi, theta = model["polys"]
n, r = len(model["e"]), acf(model["e"])
ljung_box = n * (n + 2) * np.sum(r**2 / (n - lags))
naive = np.tile(PASSENGERS[TRAIN - SEASON:TRAIN], 2)
print(name)
print("AR polynomial  ", {f"B^{i}": round(float(c), 3) for i, c in enumerate(phi) if abs(c) > 1e-9})
print("MA polynomial  ", {f"B^{i}": round(float(c), 3) for i, c in enumerate(theta) if abs(c) > 1e-9})
print(f"AICc            {model['aicc']:.1f}")
print(f"Ljung-Box p     {chi2.sf(ljung_box, 24 - sum(model['order'])):.3f}   (large = errors look like noise)")
print(f"test MAPE       {np.mean(abs(centre - test) / test):.1%}   repeat last year: {np.mean(abs(naive - test) / test):.1%}")
print(f"inside the band {np.mean((test >= low) & (test <= high)):.0%}")
plt.show()
