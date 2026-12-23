"""Structure from motion: triangulation uncertainty and bundle adjustment.

Four cameras on a rig that rolls over flat ground photograph 14 points. We triangulate the points from rough camera
poses, then refine all poses and points together with Levenberg-Marquardt (bundle adjustment).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BASELINE = 1.0    # camera spacing in m (page: 0.1 ... 1.8)
SIGMA = 1.0       # pixel noise in px (0 ... 5)
FOCAL = 600       # focal length in px (200 ... 1600); images are 640 x 480 px
OUTLIERS = 0.0    # share of wrong matches (0 ... 0.3)
ROBUST = False    # Huber loss instead of squared error
SEED = 1

HALF, VH, NC = 320, 240, 4
# the lab's 14 points (x sideways, y height, z depth), drawn once by its seeded generator
PTS = np.array([[-2.441, -1.314, 7.919], [0.995, 0.064, 5.919], [-0.169, -0.78, 6.437], [1.149, -0.727, 5.046],
                [1.32, 0.055, 5.19], [-0.66, -0.62, 6.372], [-1.018, 1.434, 5.366], [1.889, -0.928, 5.003],
                [-1.727, -0.627, 6.418], [1.309, -1.276, 7.695], [0.269, 0.365, 6.88], [2.33, 0.373, 7.724],
                [1.638, -1.38, 5.112], [-0.715, -0.224, 4.571]])
rng = np.random.default_rng(SEED)


def project(cam, X):
    """Pinhole camera at (x, 0, z), turned by th about the vertical axis: returns pixels (u, v) and depth."""
    x, z, th = cam
    dx, dz = X[..., 0] - x, X[..., 2] - z
    d = dx * np.sin(th) + dz * np.cos(th)          # depth along the optical axis
    l = dx * np.cos(th) - dz * np.sin(th)          # offset to the right
    return FOCAL * l / d, FOCAL * X[..., 1] / d, d


cams = np.array([[x, 0.0, np.arctan2(-x, 6.0)] for x in (np.arange(NC) - 1.5) * BASELINE])
obs = []                                           # (camera, point, u, v, wrong?)
for i, c in enumerate(cams):
    u, v, d = project(c, PTS)
    for j in np.flatnonzero((d > 0.05) & (abs(u) <= HALF) & (abs(v) <= VH)):
        wrong = rng.random() < OUTLIERS
        uv = rng.uniform([-HALF, -VH], [HALF, VH]) if wrong else np.array([u[j], v[j]]) + SIGMA * rng.normal(size=2)
        obs.append((i, j, *uv, wrong))
obs = np.array(obs)
tracks = [j for j in range(len(PTS)) if (obs[:, 1] == j).sum() >= 2]
obs = obs[np.isin(obs[:, 1], tracks)]
ci, tj = obs[:, 0].astype(int), np.searchsorted(tracks, obs[:, 1].astype(int))


def triangulate(cs, rows):
    """Each pixel gives two planes through its camera centre; least-squares intersection."""
    A, b = [], []
    for i, _, u, v, _ in rows:
        x, z, th = cs[int(i)]
        s, c = np.sin(th), np.cos(th)
        for n in ([FOCAL * c - u * s, 0, -FOCAL * s - u * c], [-v * s, FOCAL, -v * c]):
            n = np.array(n) / np.linalg.norm(n)
            A.append(n); b.append(n[0] * x + n[2] * z)
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]


def unpack(p):
    """Camera 1 and the sideways position of camera 2 are fixed: that removes the gauge freedom."""
    cs = np.vstack([cams[0], [cams[1, 0], p[0], p[1]], p[2:5], p[5:8]])
    return cs, p[8:].reshape(-1, 3)


def residuals(p):
    cs, X = unpack(p)
    u, v, d = project(cs[ci].T, X[tj])
    return np.where(d > 0.05, np.c_[obs[:, 2] - u, obs[:, 3] - v].T, 1e3).T.ravel()


def jacobian(p, r):
    J = np.empty((len(r), len(p)))
    for k in range(len(p)):
        q = p.copy(); h = 1e-6 * max(1, abs(p[k])); q[k] += h
        J[:, k] = -(residuals(q) - r) / h
    return J


def cost(r, k):
    e = np.hypot(r[0::2], r[1::2])
    return np.sum(np.where(ROBUST & (e > k), k * e - k * k / 2, e * e / 2))


def bundle_adjust(p, k):
    r, mu, hist = residuals(p), 1e-3, [p]
    for _ in range(30):
        e = np.hypot(r[0::2], r[1::2])
        w = np.repeat(np.where(ROBUST & (e > k), k / np.maximum(e, 1e-12), 1.0), 2)   # IRLS weights of the Huber loss
        J = jacobian(p, r)
        A, g = J.T @ (w[:, None] * J), J.T @ (w * r)
        for _ in range(12):                        # Levenberg-Marquardt: damp more until the step lowers the cost
            q = p + np.linalg.solve(A + np.diag(mu * np.diag(A) + 1e-9), g)
            rq = residuals(q)
            if cost(rq, k) < cost(r, k):
                done = (cost(r, k) - cost(rq, k)) / cost(r, k) < 1e-9
                p, r, mu = q, rq, max(1e-7, mu / 3); hist.append(p)
                break
            mu *= 4
        else:
            break
        if done:
            break
    return hist


# rough start (as if from wheel odometry), then triangulate from it
c0 = cams.copy()
c0[1:, 1] += rng.uniform(-0.4, 0.4, 3); c0[2:, 0] += rng.uniform(-0.4, 0.4, 2); c0[1:, 2] += np.radians(rng.uniform(-5, 5, 3))
X0 = np.array([triangulate(c0, obs[obs[:, 1] == j]) for j in tracks])
hist = bundle_adjust(np.r_[c0[1, 1:], c0[2:].ravel(), X0.ravel()], max(1.0, 3 * SIGMA))
rmse = [np.sqrt(np.mean(residuals(p) ** 2)) for p in hist]

# theory: depth SD with known cameras, and with cameras estimated too (sigma^2 (J'J)^-1 at the truth)
p_true = np.r_[cams[1, 1:], cams[2:].ravel(), PTS[tracks].ravel()]
J = jacobian(p_true, residuals(p_true))
C = SIGMA ** 2 * np.linalg.inv(J.T @ J)
sd_ba = np.sqrt(np.diag(C)[8:].reshape(-1, 3)[:, 2])
cov_known = [SIGMA ** 2 * np.linalg.inv(J[np.repeat(tj == t, 2)][:, 8 + 3 * t:11 + 3 * t].T
                                        @ J[np.repeat(tj == t, 2)][:, 8 + 3 * t:11 + 3 * t]) for t in range(len(tracks))]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
cs, X = unpack(hist[-1])
for c in cams:
    for a in (-1, 1):
        t = c[2] + a * np.arctan(HALF / FOCAL)
        a1.plot([c[1], c[1] + 12 * np.cos(t)], [-c[0], -c[0] - 12 * np.sin(t)], color="0.6", lw=0.7, ls=":")
tt = np.linspace(0, 2 * np.pi, 60)
for t, j in enumerate(tracks):                     # 2-sigma ellipse of (z, x) with known cameras, drawn 5x larger
    Cxz = cov_known[t][np.ix_([2, 0], [2, 0])] * np.array([[1, -1], [-1, 1]])
    ev, V = np.linalg.eigh(Cxz)
    e = V @ (2 * 5 * np.sqrt(ev)[:, None] * np.array([np.cos(tt), np.sin(tt)]))
    a1.plot(PTS[j, 2] + e[0], -PTS[j, 0] + e[1], color="C0", lw=1)
    a1.plot([PTS[j, 2], X[t, 2]], [-PTS[j, 0], -X[t, 0]], color="C1", lw=0.8)
a1.scatter(PTS[:, 2], -PTS[:, 0], s=40, facecolors="none", edgecolors="k", label="true points")
a1.scatter(X[:, 2], -X[:, 0], s=14, color="C1", label="after bundle adjustment")
a1.scatter(cams[:, 1], -cams[:, 0], marker=">", color="k", s=50, label="true cameras")
a1.scatter(cs[:, 1], -cs[:, 0], marker=">", facecolors="none", edgecolors="C1", s=60, label="estimated cameras")
a1.set(xlim=(-0.9, 9.3), ylim=(-3.1, 3.1), aspect="equal", xlabel="depth z (m), seen from above", ylabel="sideways -x (m)",
       title="ellipses: 2σ with known cameras, drawn 5× larger")
a1.legend(fontsize=8, loc="upper left")
a2.semilogy(rmse, "o-", color="C1")
a2.axhline(max(SIGMA, 1e-3), color="0.6", ls="--", lw=1, label="pixel noise σ")
a2.set(xlabel="bundle-adjustment iteration", ylabel="reprojection RMSE (px)", title="Levenberg-Marquardt")
a2.legend()

err = lambda p: np.median(np.linalg.norm(unpack(p)[1] - PTS[tracks], axis=1))
print(f"points seen by >= 2 cameras: {len(tracks)} of {len(PTS)}")
print(f"depth SD (theory): cameras known {np.mean([np.sqrt(c[2, 2]) for c in cov_known]):.3f} m, "
      f"estimated too {sd_ba.mean():.3f} m")
print(f"reprojection RMSE: {rmse[0]:.1f} -> {rmse[-1]:.2f} px in {len(hist) - 1} iterations")
print(f"median point error: {err(hist[0]):.3f} -> {err(hist[-1]):.3f} m")
plt.show()
