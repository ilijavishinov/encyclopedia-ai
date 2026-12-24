"""Spatial statistics: Moran's I, the empirical variogram and ordinary kriging.

Simulates a smooth NO2 field on a 10 km square, measures it with noise at scattered sites, fits a variogram model
by weighted least squares and krige the whole map together with its standard error.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RANGE = 3.0        # true practical correlation range of the field (km), 0.5 .. 8
NOISE = 2.0        # measurement noise sd (µg/m³), 0 .. 6
N = 80             # number of sites, 10 .. 150
LAYOUT = "random"  # "random", "cluster" or "grid"
MODEL = "exp"      # variogram model: "exp", "sph" or "gau"
SEED = 2

KM, G, MU, SIG, CUT, NB, NBR, WAVES = 10.0, 40, 30.0, 6.0, 5.0, 12, 1.5, 600
rng = np.random.default_rng(SEED)

# the field: random waves whose average covariance is Matérn 3/2 (frequencies from a 2-D t with 3 df)
ell = RANGE / 2.744                                   # correlation 0.05 at RANGE
w = rng.normal(size=(WAVES, 2)) / (ell * np.sqrt(rng.chisquare(3, WAVES) / 3))[:, None]
phase = rng.uniform(0, 2 * np.pi, WAVES)
def field(xy): return MU + SIG * np.sqrt(2 / WAVES) * np.cos(xy @ w.T + phase).sum(1)

if LAYOUT == "grid":
    k = round(np.sqrt(N)); g1 = (np.arange(k) + 0.5) * KM / k
    sites = np.array([(a, b) for a in g1 for b in g1])
elif LAYOUT == "cluster":
    centres = rng.uniform(1, 9, (6, 2))
    sites = np.clip(centres[np.arange(N) % 6] + 0.6 * rng.normal(size=(N, 2)), 0.05, KM - 0.05)
else:
    sites = rng.uniform(0, KM, (N, 2))
z = field(sites) + NOISE * rng.normal(size=len(sites))
n = len(z)
D = np.linalg.norm(sites[:, None] - sites[None], axis=2)

# Moran's I with neighbours closer than NBR km, and its z-score under normality
W = ((D < NBR) & (D > 0)).astype(float)
dev = z - z.mean()
S0 = W.sum()
I = n / S0 * (dev @ W @ dev) / (dev @ dev)
E = -1 / (n - 1)
S1, S2 = 2 * S0, ((W.sum(0) + W.sum(1)) ** 2).sum()
VarI = (n * n * S1 - n * S2 + 3 * S0 ** 2) / ((n * n - 1) * S0 ** 2) - E ** 2

# empirical variogram: half squared differences of all pairs, averaged in distance bins
iu = np.triu_indices(n, 1)
h, g = D[iu], 0.5 * (z[:, None] - z[None])[iu] ** 2
keep = h < CUT
b = (h[keep] / (CUT / NB)).astype(int)
cnt = np.bincount(b, minlength=NB)
ok = cnt > 0
hb = (np.bincount(b, h[keep], NB)[ok] / cnt[ok])
gb = (np.bincount(b, g[keep], NB)[ok] / cnt[ok])
nb = cnt[ok]

shapes = {"exp": lambda h, r: 1 - np.exp(-3 * h / r), "gau": lambda h, r: 1 - np.exp(-3 * (h / r) ** 2),
          "sph": lambda h, r: np.where(h < r, 1.5 * h / r - 0.5 * (h / r) ** 3, 1.0)}
f = shapes[MODEL]
best = (np.inf, 0, 0, 1)
for r in np.linspace(0.2, 10, 120):     # weighted least squares (weights N_h / h^2) for nugget and partial sill
    X, wt = np.column_stack([np.ones_like(hb), f(hb, r)]), nb / hb ** 2
    c0, c1 = np.linalg.lstsq(X * np.sqrt(wt)[:, None], gb * np.sqrt(wt), rcond=None)[0]   # (a flat shape is collinear)
    if c0 < 0: c0, c1 = 0, max(0, (wt * X[:, 1] * gb).sum() / (wt * X[:, 1] ** 2).sum())
    if c1 < 0: c0, c1 = (wt * gb).sum() / wt.sum(), 0
    sse = (wt * (gb - c0 - c1 * f(hb, r)) ** 2).sum()
    if sse < best[0]: best = (sse, c0, c1, r)
_, c0, c1, r = best

# ordinary kriging of the smooth field: one (n+1) x (n+1) system with the Lagrange row, solved for all cells at once
cov = lambda d: c1 * (1 - f(d, r))
A = np.ones((n + 1, n + 1)); A[n, n] = 0
A[:n, :n] = cov(D) + np.eye(n) * (c0 + 1e-6 * (c0 + c1))   # tiny jitter: a Gaussian model with no nugget is near-singular
cells = (np.arange(G) + 0.5) * KM / G
gx, gy = np.meshgrid(cells, cells[::-1])
grid = np.column_stack([gx.ravel(), gy.ravel()])
B = np.vstack([cov(np.linalg.norm(sites[:, None] - grid[None], axis=2)), np.ones(len(grid))])
lam = np.linalg.solve(A, B)
pred = lam[:n].T @ z
se = np.sqrt(np.maximum(0, c1 - (lam[:n] * B[:n]).sum(0) - lam[n]))
truth = field(grid)
err = pred - truth

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
ext, vl = (0, KM, 0, KM), dict(vmin=MU - 2.5 * SIG, vmax=MU + 2.5 * SIG, cmap="viridis")
for a, img, title, kw in [(ax[0, 0], truth, "true field + sites", vl), (ax[0, 1], pred, "kriged prediction", vl),
                          (ax[1, 0], se, "kriging standard error", dict(cmap="magma"))]:
    im = a.imshow(img.reshape(G, G), extent=ext, **kw)
    a.scatter(*sites.T, s=10, c="k" if a is not ax[0, 0] else z, ec="k", **({} if a is not ax[0, 0] else vl))
    a.set(title=title, xlabel="km", ylabel="km"); a.grid(False); fig.colorbar(im, ax=a, shrink=0.8)
v = ax[1, 1]
v.scatter(hb, gb, s=10 + 60 * np.sqrt(nb / nb.max()), color="C0", label="empirical variogram")
hh = np.linspace(0.001, CUT, 200)
v.plot(hh, c0 + c1 * f(hh, r), color="C1", lw=2, label=f"fitted {MODEL} model")
u = np.sqrt(3) * hh / ell
v.plot(hh, NOISE ** 2 + SIG ** 2 * (1 - (1 + u) * np.exp(-u)), "--", color="0.5", label="model the field came from")
v.set(xlabel="distance h (km)", ylabel="semivariance", title="variogram", ylim=(0, None))
v.legend()

print(f"sites {n}   Moran's I {I:.2f} (expected {E:.2f}, z = {(I - E) / np.sqrt(VarI):.1f})")
print(f"fitted {MODEL}: nugget {c0:.1f}  sill {c0 + c1:.1f}  range {r:.1f} km")
print(f"map RMSE vs truth {np.sqrt(np.mean(err ** 2)):.2f}   mean kriging s.e. {se.mean():.2f}   "
      f"truth within ±1.96 s.e. {np.mean(np.abs(err) <= 1.96 * se):.0%}")
plt.show()
