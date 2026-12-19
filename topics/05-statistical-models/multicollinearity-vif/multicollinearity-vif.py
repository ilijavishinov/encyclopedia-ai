"""Multicollinearity & VIF.

Repeats a study 400 times with two predictors that move together, to show that
their total effect is known precisely while the split between them is not.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_dist, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
RHO = 0.95        # correlation of x1 and x2
N = 40
NOISE = 2.0
METHOD = "ols"    # ols, ridge, drop (leave x2 out)
RIDGE = 0.1       # ridge penalty as a fraction of n
X_NEW = (1.5, -1.5)  # case for which we want a prediction
STUDIES = 400
SEED = 1
BETA = np.array([1.0, 1.0])


def make_predictors(rng):
    """Two centred columns with variance 1 and exactly the requested sample correlation."""
    Z = rng.normal(size=(N, 2))
    Q, _ = np.linalg.qr(Z - Z.mean(0))
    Q *= np.sqrt(N)
    return np.column_stack([Q[:, 0], RHO * Q[:, 0] + np.sqrt(1 - RHO**2) * Q[:, 1]])


def estimate(X, Y):
    """One row of coefficients per study (Y has one column per study, already centred)."""
    if METHOD == "drop":
        return np.column_stack([X[:, 0] @ Y / N, np.zeros(Y.shape[1])])
    penalty = RIDGE * N if METHOD == "ridge" else 0
    return np.linalg.solve(X.T @ X + penalty * np.eye(2), X.T @ Y).T


def mean_se(x0):
    """Standard error of the fitted mean at x0 (least squares)."""
    x0 = np.asarray(x0)
    return NOISE * np.sqrt(1 / N + np.einsum("...i,ij,...j->...", x0, np.linalg.inv(X.T @ X), x0))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = make_predictors(rng)
Y = (X @ BETA)[:, None] + rng.normal(0, NOISE, (N, STUDIES))
Y -= Y.mean(0)
estimates = estimate(X, Y)

r2_of_x1 = np.corrcoef(X.T)[0, 1]**2             # R² of regressing x1 on the other predictor
vif = 1 / (1 - r2_of_x1)
covariance = NOISE**2 * np.linalg.inv(X.T @ X)   # theory for least squares

# significance tests of the ordinary least-squares fit in every study
ols = np.linalg.solve(X.T @ X, X.T @ Y)
explained = ((X @ ols)**2).sum(0)
s2 = ((Y - X @ ols)**2).sum(0) / (N - 3)
t = ols / np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X))[:, None])
t_significant = abs(t) > t_dist.ppf(0.975, N - 3)
f_significant = explained / 2 / s2 > f_dist.ppf(0.95, 2, N - 3)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "cloud"], ["vif", "vif"]], figsize=(9, 7.5),
                             height_ratios=[1.6, 1], layout="constrained")
g = np.linspace(-3, 3, 121)
se_map = mean_se(np.stack(np.meshgrid(g, g), -1))
image = ax["map"].imshow(se_map, origin="lower", extent=(-3, 3, -3, 3), vmin=0, vmax=4)
fig.colorbar(image, ax=ax["map"], label="standard error of the prediction", shrink=0.8)
ax["map"].scatter(*X.T, s=16, color="C1", edgecolor="white", lw=0.4)
ax["map"].plot(*X_NEW, "kx", ms=10, mew=2.5)
ax["map"].set(title="where the data can predict", xlabel="x1", ylabel="x2", xlim=(-3, 3), ylim=(-3, 3))
ax["map"].grid(False)

values, vectors = np.linalg.eigh(covariance)     # 95% ellipse from theory
angle = np.linspace(0, 2 * np.pi, 200)
ellipse = BETA + (2.448 * np.sqrt(values) * np.c_[np.cos(angle), np.sin(angle)]) @ vectors.T
ax["cloud"].scatter(*estimates.T, s=8, alpha=0.5, label="one simulated study")
ax["cloud"].plot(*ellipse.T, "--", color="0.4", label="95% region, least squares")
ax["cloud"].plot(*BETA, "x", color="C7", ms=10, mew=2.5, label="true effects")
ax["cloud"].axhline(0, color="0.6", lw=0.8)
ax["cloud"].axvline(0, color="0.6", lw=0.8)
ax["cloud"].set(title=f"estimates ({METHOD})", xlabel="effect of x1", ylabel="effect of x2", aspect="equal")
ax["cloud"].legend(loc="upper right")

rho = np.linspace(0, 0.995, 300)
ax["vif"].plot(rho, 1 / (1 - rho**2))
ax["vif"].plot(RHO, vif, "o", color="C7")
for level in (5, 10):
    ax["vif"].axhline(level, color="0.5", ls=":")
ax["vif"].set(title="variance inflation factor", xlabel="correlation", ylabel="VIF",
              ylim=(0, max(22, 1.1 * vif)))

print(f"VIF                                {vif:.1f}")
print("average estimates                  {:.2f}, {:.2f}  (true 1, 1)".format(*estimates.mean(0)))
print(f"spread of the x1 estimate          {estimates[:, 0].std(ddof=1):.2f}"
      f"  (least squares in theory {covariance[0, 0]**0.5:.3f})")
print(f"studies with a wrong sign          {(estimates < 0).any(1).mean():.0%}")
print(f"F-test significant                 {f_significant.mean():.0%}")
print(f"F significant, but neither t-test  {(f_significant & ~t_significant.any(0)).mean():.0%}")
print(f"standard error at {X_NEW}     {mean_se(X_NEW):.2f},  at (1.5, 1.5) {mean_se((1.5, 1.5)):.2f}")
plt.show()
