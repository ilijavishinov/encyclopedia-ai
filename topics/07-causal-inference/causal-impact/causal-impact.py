"""Interrupted time series: a CausalImpact-style structural model against segmented regression.

Simulates 100 days with an intervention, fits a local level + weekly seasonal + regression-on-a-control
model on the pre-period with a Kalman filter (maximum likelihood), simulates counterfactual paths, and
compares the cumulative effect with segmented regression with AR(1) errors (Prais-Winsten).
NumPy's random numbers differ from the page's, so SEED=1 here is a different sample from the page's.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

# --- knobs (same as on the page) ---------------------------------------
T0 = 70          # intervention day (30..90)
EFFECT = 5.0     # true effect per day
NOISE = 1.0      # SD of the outcome's noise
SEASON = 3.0     # weekly seasonality amplitude
CORR = 0.9       # how strongly the control follows the outcome's hidden drift (0..1)
SEED = 1
TT, SP, M, NSIM = 100, 7, 8, 1000

rng = np.random.default_rng(SEED)
pat = np.sin(2 * np.pi * np.arange(SP) / SP) + 0.5 * np.cos(4 * np.pi * np.arange(SP) / SP)
t = np.arange(TT)
f, g = np.cumsum(rng.normal(0, 0.8, TT)), np.cumsum(rng.normal(0, 0.8, TT))   # common drift, control's own drift
y = 100 + f + SEASON * pat[t % SP] + rng.normal(0, NOISE, TT) + EFFECT * (t >= T0)
x = 50 + CORR * f + np.sqrt(1 - CORR**2) * g + rng.normal(0, 0.3, TT)

# state: [level, beta, 6 seasonal dummies]; transition Tm, level noise only
Tm = np.zeros((M, M))
Tm[0, 0] = Tm[1, 1] = 1
Tm[2, 2:] = -1
Tm[3:, 2:-1] = np.eye(SP - 2)


def kfilter(q, n):
    """Kalman filter on days < n with obs variance 1 and level variance q; returns state, cov, scale, loglik."""
    a, P, sv, slf, cnt = np.zeros(M), 1e6 * np.eye(M), 0.0, 0.0, 0
    for k in range(n):
        Z = np.r_[1, x[k], 1, np.zeros(SP - 2)]
        Mv, v = P @ Z, y[k] - Z @ a
        F = Z @ Mv + 1
        a, P = a + Mv * v / F, P - np.outer(Mv, Mv) / F
        if k >= 9:                                        # skip the diffuse start
            sv, slf, cnt = sv + v * v / F, slf + np.log(F), cnt + 1
        a, P = Tm @ a, Tm @ P @ Tm.T
        P[0, 0] += q
    s2 = sv / cnt
    return a, P, s2, -0.5 * slf - 0.5 * cnt * np.log(s2)


lq = minimize_scalar(lambda z: -kfilter(10**z, T0)[3], bounds=(-4, 1), method="bounded").x
q = 10**lq
a, P, s2, _ = kfilter(q, T0)
P = P * s2
H = TT - T0
sims = np.empty((NSIM, H))                                # counterfactual paths
for m in range(NSIM):
    al = rng.multivariate_normal(a, P + 1e-9 * np.eye(M))
    for h in range(H):
        sims[m, h] = al[0] + al[1] * x[T0 + h] + al[2] + rng.normal(0, np.sqrt(s2))
        al = Tm @ al
        al[0] += rng.normal(0, np.sqrt(q * s2))
cum = np.cumsum(y[T0:] - sims, axis=1)
band = np.percentile(sims, [2.5, 97.5], axis=0)
cum_band = np.percentile(cum, [2.5, 97.5], axis=0)

# segmented regression with seasonal dummies and AR(1) errors
post = (t >= T0).astype(float)
X = np.c_[np.ones(TT), t / TT, post, post * (t - T0) / TT, (t[:, None] % SP == np.arange(1, SP)).astype(float)]


def ols(Xm, ym):
    b = np.linalg.lstsq(Xm, ym, rcond=None)[0]
    r = ym - Xm @ b
    return b, r @ r / (len(ym) - Xm.shape[1]) * np.linalg.inv(Xm.T @ Xm)


b_ols, V_ols = ols(X, y)
b, rho = b_ols, 0.0
for _ in range(8):                                        # Prais-Winsten iterations
    e = y - X @ b
    rho = np.clip(e[1:] @ e[:-1] / (e[:-1] @ e[:-1]), -0.98, 0.98)
    k = np.sqrt(1 - rho**2)
    Xs, ys = np.r_[k * X[:1], X[1:] - rho * X[:-1]], np.r_[k * y[:1], y[1:] - rho * y[:-1]]
    b, V = ols(Xs, ys)
C = np.zeros((H, X.shape[1]))                             # row h: cumulative effect after h + 1 days
C[:, 2], C[:, 3] = np.arange(1, H + 1), np.cumsum(np.arange(H) / TT)
seg_cum, seg_se = C @ b, np.sqrt(np.einsum("ij,jk,ik->i", C, V, C))
cf_seg = X[:, [0, 1] + list(range(4, X.shape[1]))] @ b[[0, 1] + list(range(4, X.shape[1]))]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
a1.axvspan(T0 - 0.5, TT - 1, color="0.6", alpha=0.15)
a1.plot(t, y, "k", lw=1.3, label="observed outcome")
a1.fill_between(t[T0:], *band, color="C0", alpha=0.25)
a1.plot(t[T0:], sims.mean(0), "C0", lw=2, label="structural model: counterfactual, 95%")
a1.plot(t, cf_seg, "C1--", lw=1.6, label="segmented regression without the break")
a1.set(xlabel="day", ylabel="outcome")
a1.legend(fontsize=8)
hs = np.arange(1, H + 1)
a2.fill_between(hs, *cum_band, color="C0", alpha=0.25)
a2.plot(hs, cum.mean(0), "C0", lw=2.2, label="structural model")
a2.fill_between(hs, seg_cum - 1.96 * seg_se, seg_cum + 1.96 * seg_se, color="C1", alpha=0.15)
a2.plot(hs, seg_cum, "C1--", lw=2, label="segmented regression, AR(1)")
a2.plot(hs, EFFECT * hs, "k:", lw=1.6, label="truth")
a2.axhline(0, color="0.6", lw=1)
a2.set(xlabel="days since the intervention", ylabel="cumulative effect")
a2.legend(fontsize=8)

print(f"true cumulative effect {EFFECT * H:.0f}")
print(f"structural model {cum.mean(0)[-1]:.0f} [{cum_band[0, -1]:.0f}, {cum_band[1, -1]:.0f}];"
      f" level/noise variance ratio {q:.3f}, beta {a[1]:.2f}")
print(f"segmented, AR(1): {seg_cum[-1]:.0f} ± {1.96 * seg_se[-1]:.0f} (rho {rho:.2f});"
      f" plain OLS: {C[-1] @ b_ols:.0f} ± {1.96 * np.sqrt(C[-1] @ V_ols @ C[-1]):.0f}")
plt.show()
