"""Measurement error in a predictor: attenuation, its corrections and its side effects.

Adds noise to x, shows that the regression slope shrinks by the reliability, undoes it by
division and by SIMEX, and computes how much credit leaks to an innocent correlated variable.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KIND = "classical"   # classical: reading = truth + noise;  berkson: truth = set value + noise
ERROR_SD = 1.0       # sd of the error in x (the true x has sd 1)
NOISE_Y = 0.5        # sd of the noise in y
N = 200              # people
READINGS = 1         # readings averaged per person (classical only)
RHO = 0.7            # correlation of the true x with an innocent variable z
STUDIES = 600        # repeated studies in the histogram
SEED = 3

SLOPE = 1.0
ADDED = np.array([0, 0.5, 1, 1.5, 2])    # SIMEX: extra noise, as a multiple of the error variance
SIMEX_REPEATS = 60
error_sd = ERROR_SD / np.sqrt(READINGS) if KIND == "classical" else ERROR_SD


# --- data and methods ----------------------------------------------------
def simulate(rng, studies=1):
    """True x, measured (or set) w, and outcome y; one study per row."""
    base, noise = rng.normal(size=(studies, N)), error_sd * rng.normal(size=(studies, N))
    x, w = (base, base + noise) if KIND == "classical" else (base + noise, base)
    return x, w, SLOPE * x + NOISE_Y * rng.normal(size=(studies, N))


def slope(w, y):
    """Least-squares slope of y on w, along the last axis."""
    w = w - w.mean(-1, keepdims=True)
    return (w * y).sum(-1) / (w**2).sum(-1)


def corrected(w, y):
    """Divide by the estimated reliability; the error variance is assumed known from repeated readings."""
    total = w.var(-1, ddof=1)
    return slope(w, y) * total / np.maximum(total - error_sd**2, 0.05 * total)


def simex(w, y, rng):
    """Add more noise, watch the slope decay, extrapolate a parabola back to -1 (no noise at all)."""
    slopes = [slope(w + np.sqrt(a) * error_sd * rng.normal(size=(SIMEX_REPEATS, N)), y).mean() for a in ADDED]
    return np.array(slopes), np.polynomial.Polynomial.fit(ADDED, slopes, 2)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x, w, y = (v[0] for v in simulate(rng))
naive, fixed = slope(w, y), corrected(w, y)
simex_slopes, parabola = simex(w, y, rng)

_, many_w, many_y = simulate(rng, STUDIES)
all_naive, all_fixed = slope(many_w, many_y), corrected(many_w, many_y)

reliability = 1 / (1 + error_sd**2) if KIND == "classical" else 1.0
lam = np.linspace(0, 1, 200)
credit_x = lambda r: SLOPE * r * (1 - RHO**2) / (1 - r * RHO**2)      # y regressed on (w, z)
credit_z = lambda r: SLOPE * RHO * (1 - r) / (1 - r * RHO**2)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["simex", "credit"], ["hist", "hist"]], figsize=(9, 9.5),
                             height_ratios=[1.6, 1, 0.9], layout="constrained")
p = ax["data"]
p.hlines(y[:60], x[:60], w[:60], color="0.6", lw=0.7)
p.plot(w, y, "o", color="0.6", ms=4, label="measured" if KIND == "classical" else "set value")
p.plot(x[:60], y[:60], "o", mfc="none", color="C2", ms=5, label="true position (60 shown)")
ends = np.array([-4.2, 4.2])
p.plot(ends, SLOPE * ends, color="C2", lw=2.5, label="true line")
p.plot(ends, y.mean() + naive * (ends - w.mean()), color="C1", lw=2.5, label="fitted line")
if KIND == "classical":
    p.plot(ends, y.mean() + fixed * (ends - w.mean()), "--", color="C0", lw=2.5, label="corrected line")
p.set(xlim=ends, ylim=(-4, 4), xlabel="x", ylabel="y", title="error in x moves points sideways")
p.legend()

p = ax["simex"]
p.axhline(SLOPE, color="C2", label="true slope")
if KIND == "classical":
    grid = np.linspace(-1, 2, 100)
    p.plot(grid, SLOPE / (1 + (1 + grid) * error_sd**2), "--", color="0.6", label="exact decay")
    p.plot(grid, parabola(grid), color="C6", label="SIMEX parabola")
    p.plot(ADDED, simex_slopes, "o", color="C1")
    p.plot(-1, parabola(-1), "o", color="C6", ms=9)
p.set(ylim=(0, 1.3), xlabel="added noise (−1: none left)", ylabel="slope", title="SIMEX")
p.legend()

p = ax["credit"]
p.plot(lam, credit_x(lam), color="C1", label="noisy x")
p.plot(lam, credit_z(lam), color="C7", label="innocent z (true effect 0)")
p.plot([reliability] * 2, [credit_x(reliability), credit_z(reliability)], "ko")
p.set(xlabel="reliability of x", ylabel="coefficient", title="who gets the credit in y ~ x + z")
p.legend()

p = ax["hist"]
bins = np.linspace(0, 2, 81)
p.hist(all_naive, bins, color="C1", alpha=0.7, label="naive slope")
if KIND == "classical":
    p.hist(all_fixed, bins, color="C0", alpha=0.5, label="corrected slope")
p.axvline(SLOPE, color="C2", lw=2)
p.set(xlabel="slope estimate", ylabel="studies", title=f"{STUDIES} repeated studies of {N} people")
p.legend()

print(f"naive slope             {naive:.3f}   studies {all_naive.mean():.2f} ± {all_naive.std():.2f}")
if KIND == "classical":
    print(f"reliability             {reliability:.2f}")
    print(f"corrected by 1/λ        {fixed:.3f}   studies {all_fixed.mean():.2f} ± {all_fixed.std():.2f}")
    print(f"corrected by SIMEX      {parabola(-1):.3f}")
print(f"coefficient of z        {credit_z(reliability):.2f}   (its true effect is 0)")
plt.show()
