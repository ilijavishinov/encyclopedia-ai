"""EKF, UKF and ensemble Kalman filter on a range-bearing tracking problem, against a particle filter.

A target moves with constant velocity plus small random accelerations; a sensor at the origin measures
range and bearing. All filters start from the same Gaussian guess. Prints position RMSE and the average
NEES (about 2 when a filter's stated uncertainty is honest). Single runs vary a lot: try several SEEDs.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BEARING_DEG = 15.0   # bearing noise in degrees (0.5..20): the nonlinearity
RANGE_SD = 0.5       # range noise (0.1..5)
N_ENS = 20           # EnKF ensemble size (5..200)
SEED = 1
TS, QA, NP = 40, 0.15, 2000

rng = np.random.default_rng(SEED)
F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1.0]])
G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1.0]])
Q = QA**2 * G @ G.T
R = np.diag([RANGE_SD**2, np.radians(BEARING_DEG) ** 2])
P0 = np.diag([25, 25, 0.25, 0.25])
wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))


def h(x):                                              # range and bearing; works on (4,) or (n, 4)
    return np.stack([np.hypot(x[..., 0], x[..., 1]), np.arctan2(x[..., 1], x[..., 0])], -1)


def jac(x):
    r2 = x[0] ** 2 + x[1] ** 2
    r = np.sqrt(r2)
    return np.array([[x[0] / r, x[1] / r, 0, 0], [-x[1] / r2, x[0] / r2, 0, 0]])


def gauss_update(m, P, Pxz, Szz, z_pred, z):
    K = Pxz @ np.linalg.inv(Szz)
    v = z - z_pred
    v[1] = wrap(v[1])
    return m + K @ v, P - K @ Szz @ K.T


# truth and measurements
x, X, Z = np.array([-22, 36, 1.2, -0.35]), [], []
for t in range(TS + 1):
    if t:
        x = F @ x + G @ rng.normal(0, QA, 2)
    X.append(x)
    Z.append(h(x) + rng.normal(0, [RANGE_SD, np.radians(BEARING_DEG)]))
X, Z = np.array(X), np.array(Z)

m0 = X[0] + np.linalg.cholesky(P0) @ rng.standard_normal(4)
me, Pe, mu, Pu = m0.copy(), P0.copy(), m0.copy(), P0.copy()
E = rng.multivariate_normal(m0, P0, N_ENS)
parts = rng.multivariate_normal(m0, P0, NP)
est = {k: [] for k in ["EKF", "UKF", "EnKF", "particle filter"]}
for t in range(TS + 1):
    z = Z[t]
    if t:                                              # predict: linear motion
        me, Pe, mu, Pu = F @ me, F @ Pe @ F.T + Q, F @ mu, F @ Pu @ F.T + Q
        E = E @ F.T + rng.multivariate_normal(np.zeros(4), Q, N_ENS)
        parts = parts @ F.T + rng.multivariate_normal(np.zeros(4), Q, NP)
    # EKF: tangent of the sensor at the predicted mean
    H = jac(me)
    me, Pe = gauss_update(me, Pe, Pe @ H.T, H @ Pe @ H.T + R, h(me), z)
    # UKF: 2n + 1 sigma points with lambda = 0 (mean weight 0, covariance weight 2 on the centre)
    S = np.linalg.cholesky(Pu) * 2.0                   # sqrt(n) = 2 for n = 4
    sig = np.vstack([mu, mu + S.T, mu - S.T])
    wm, wc = np.r_[0, np.full(8, 1 / 8)], np.r_[2, np.full(8, 1 / 8)]
    Zs = h(sig)
    Zs[:, 1] = h(mu)[1] + wrap(Zs[:, 1] - h(mu)[1])
    zm = wm @ Zs
    dz, dx = Zs - zm, sig - mu
    mu, Pu = gauss_update(mu, Pu, (wc * dx.T) @ dz, (wc * dz.T) @ dz + R, zm, z)
    # EnKF with perturbed observations
    Ze = h(E)
    Ze[:, 1] = h(E.mean(0))[1] + wrap(Ze[:, 1] - h(E.mean(0))[1])
    dxe, dze = E - E.mean(0), Ze - Ze.mean(0)
    K = (dxe.T @ dze / (N_ENS - 1)) @ np.linalg.inv(dze.T @ dze / (N_ENS - 1) + R)
    innov = z + rng.multivariate_normal(np.zeros(2), R, N_ENS) - Ze
    innov[:, 1] = wrap(innov[:, 1])
    E = E + innov @ K.T
    # particle filter: weight, estimate, systematic resampling
    d = z - h(parts)
    d[:, 1] = wrap(d[:, 1])
    lw = -0.5 * ((d / np.sqrt(np.diag(R))) ** 2).sum(1)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    pm = w @ parts
    Pp = ((parts - pm).T * w) @ (parts - pm)
    parts = parts[np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(NP)) / NP), NP - 1)]
    for k, (a, B) in zip(est, [(me, Pe), (mu, Pu), (E.mean(0), np.cov(E.T)), (pm, Pp)]):
        est[k].append((a.copy(), B.copy()))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
a1.plot(X[:, 0], X[:, 1], "k--", lw=1.4, label="true path")
a1.plot(0, 0, "ko")
a1.annotate("sensor", (0, 0), xytext=(4, -4), textcoords="offset points")
th = np.linspace(0, 2 * np.pi, 100)
for i, (k, v) in enumerate(est.items()):
    M = np.array([a[:2] for a, _ in v])
    a1.plot(M[:, 0], M[:, 1], f"C{i}", lw=1.4, label=k)
    vals, vecs = np.linalg.eigh(v[-1][1][:2, :2])  # final 2-sigma ellipse
    a1.plot(*(M[-1][:, None] + vecs @ (2 * np.sqrt(vals)[:, None] * [np.cos(th), np.sin(th)])), f"C{i}", lw=2)
a1.set(xlabel="x", ylabel="y", aspect="equal", title=f"bearing noise {BEARING_DEG}°, range noise {RANGE_SD}")
a1.legend(fontsize=8)
for i, (k, v) in enumerate(est.items()):
    err = np.hypot(*(np.array([a[:2] for a, _ in v]) - X[:, :2]).T)
    nees = [(X[t, :2] - a[:2]) @ np.linalg.solve(B[:2, :2], X[t, :2] - a[:2]) for t, (a, B) in enumerate(v)]
    a2.plot(err, f"C{i}", lw=2.4 if k == "particle filter" else 1.6, label=k)
    print(f"{k:16s} RMSE {np.sqrt(np.mean(err[1:] ** 2)):.2f}   mean NEES {np.mean(nees[1:]):.1f}")
a2.set(xlabel="time step", ylabel="position error")
a2.legend(fontsize=8)
plt.show()
