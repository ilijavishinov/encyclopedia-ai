"""Dynamic regression: a regression on a lagged driver with AR(1) errors, fitted and used to forecast.

y_t = 20 + beta * x_{t-k} + eta_t with eta_t = phi * eta_{t-1} + eps_t. The script fits ordinary least squares
and a regression with AR(1) errors (conditional least squares over a grid of phi, like Cochrane-Orcutt), draws
both forecasts with 95% intervals, the residual autocorrelations, and a Monte Carlo check of interval coverage.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 2              # lag of the driver's effect, 0 .. 6
BETA = 1.0         # effect of the driver, 0 .. 2
PHI = 0.8          # error autocorrelation, 0 .. 0.95
SCENARIO = "up"    # future driver: "mean" (10), "last" (stays), "up" (12), "down" (8)
SEED = 1
MC = 300           # simulated histories for the coverage check
T, H, BURN, PHX = 120, 24, 60, 0.8     # history length, horizon, burn-in, driver's own AR(1) coefficient


def simulate(rng, phi=PHI, beta=BETA):
    n = BURN + T + H
    x, eta = np.empty(n), np.empty(n)
    xv = e = 0.0
    for t in range(n):
        xv = PHX * xv + rng.normal(0, np.sqrt(1 - PHX ** 2))
        e = phi * e + rng.normal()
        x[t], eta[t] = 10 + xv, e
    last = x[BURN + T - 1]
    x[BURN + T:] = {"mean": 10, "last": last, "up": 12, "down": 8}[SCENARIO]
    xlag = x[np.maximum(np.arange(n) - K, 0)]
    y = 20 + beta * xlag + eta
    return x[BURN:], y[BURN:], xlag[BURN:]


def ls(z, y):
    """Least squares of y on [1, z]: coefficients, residual sum of squares, (X'X)^-1."""
    X = np.column_stack([np.ones_like(z), z])
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    return b, ((y - X @ b) ** 2).sum(), inv


def fit_ols(z, y):
    b, rss, inv = ls(z, y)
    s2 = rss / (len(y) - 2)
    return dict(b=b, s2=s2, inv=inv, se=np.sqrt(s2 * inv[1, 1]), res=y - b[0] - b[1] * z)


def fit_ar(z, y):
    """Quasi-difference with each trial phi and keep the phi with the smallest residual sum of squares."""
    def at(ph):
        return ls(z[1:] - ph * z[:-1], y[1:] - ph * y[:-1])
    grid = np.arange(-0.95, 0.995, 0.01)
    best = grid[np.argmin([at(p)[1] for p in grid])]
    fine = np.arange(best - 0.01, best + 0.01, 0.0005)
    best = fine[np.argmin([at(p)[1] for p in fine])]
    b, rss, inv = at(best)
    s2 = rss / (len(y) - 1 - 3)
    b0 = b[0] / (1 - best)
    return dict(phi=best, b=np.array([b0, b[1]]), s2=s2, se=np.sqrt(s2 * inv[1, 1]), res=y - b0 - b[1] * z)


def forecasts(zf, O, A):
    X = np.column_stack([np.ones_like(zf), zf])
    m_ols = X @ O["b"]
    s_ols = np.sqrt(O["s2"] * (1 + np.einsum("ij,jk,ik->i", X, O["inv"], X)))
    h = np.arange(1, len(zf) + 1)
    m_ar = X @ A["b"] + A["phi"] ** h * A["res"][-1]
    s_ar = np.sqrt(A["s2"] * (1 - A["phi"] ** (2 * h)) / (1 - A["phi"] ** 2))
    return m_ols, s_ols, m_ar, s_ar


def acf(r, lags=10):
    r = r - r.mean()
    return np.array([(r[l:] * r[:len(r) - l]).sum() / (r * r).sum() for l in range(1, lags + 1)])


x, y, xlag = simulate(np.random.default_rng(SEED))
O, A = fit_ols(xlag[:T], y[:T]), fit_ar(xlag[:T], y[:T])
m_ols, s_ols, m_ar, s_ar = forecasts(xlag[T:], O, A)
innov = A["res"][1:] - A["phi"] * A["res"][:-1]

# Monte Carlo: how often does each 95% interval for beta cover the true beta?
rng = np.random.default_rng(1000)
cover = np.zeros(2)
for _ in range(MC):
    _, yy, zz = simulate(rng)
    o, a = fit_ols(zz[:T], yy[:T]), fit_ar(zz[:T], yy[:T])
    cover += [abs(o["b"][1] - BETA) < 1.96 * o["se"], abs(a["b"][1] - BETA) < 1.96 * a["se"]]
cover /= MC

# --- draw ---------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 3.9), layout="constrained", width_ratios=[2.2, 1, 1])
t, tf = np.arange(60, T), np.arange(T, T + H)
ax1.plot(t, y[60:T], color="k", lw=1.2, label="history")
ax1.plot(tf, y[T:], ":", color="k", label="what happened (simulated)")
ax1.plot(tf, m_ar, color="C0", lw=2, label="regression + AR(1) errors")
ax1.fill_between(tf, m_ar - 1.96 * s_ar, m_ar + 1.96 * s_ar, color="C0", alpha=0.2)
ax1.plot(tf, m_ols, "--", color="C1", lw=2, label="OLS regression")
ax1.fill_between(tf, m_ols - 1.96 * s_ols, m_ols + 1.96 * s_ols, color="C1", alpha=0.15)
ax1.set(xlabel="period", ylabel="target y", title=f"forecasts with 95% intervals (scenario: {SCENARIO})")
ax1.legend(fontsize=8, loc="upper left")

lags = np.arange(1, 11)
ax2.bar(lags - 0.2, acf(O["res"]), 0.4, color="C1", label="OLS residuals")
ax2.bar(lags + 0.2, acf(innov), 0.4, color="C0", label="AR(1) innovations")
ax2.axhspan(-1.96 / np.sqrt(T), 1.96 / np.sqrt(T), color="0.85", zorder=0)
ax2.set(xlabel="lag", ylabel="autocorrelation", title="what is left over")
ax2.legend(fontsize=8)

ax3.bar(["OLS", "AR(1) errors"], cover * 100, color=["C1", "C0"])
ax3.axhline(95, color="k", ls="--", lw=1)
ax3.set(ylim=(0, 100), ylabel="% of intervals covering the true beta", title=f"{MC} simulated histories")

print(f"OLS:            beta = {O['b'][1]:.2f} +- {1.96 * O['se']:.2f}")
print(f"AR(1) errors:   beta = {A['b'][1]:.2f} +- {1.96 * A['se']:.2f}, phi = {A['phi']:.2f}")
print(f"beta interval coverage over {MC} runs: OLS {cover[0]:.0%}, AR(1) errors {cover[1]:.0%}")
print(f"1-step forecast: OLS {m_ols[0]:.2f}, AR(1) {m_ar[0]:.2f}, actual {y[T]:.2f}")
plt.show()
