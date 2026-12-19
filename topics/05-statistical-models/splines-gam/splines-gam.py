"""Penalised B-splines (P-splines), the building block of GAMs.

Builds B-spline bumps with the Cox-de Boor recursion, fits their heights with a
smoothness penalty, and picks the penalty by generalized cross-validation.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "damped wave"  # damped wave, smooth bump, near-step
KNOT_INTERVALS = 15       # 3 .. 40
DEGREE = 3                # 1 = linear, 2 = quadratic, 3 = cubic pieces
LOG_LAMBDA = 0.5          # log10 of the smoothing parameter, -4 .. 5
NOISE = 0.25              # standard deviation of the noise, 0.02 .. 0.8
N = 120
SEED = 1

TRUTH = {"damped wave": lambda x: np.sin(3 * x) * np.exp(-0.25 * x) + 0.2,
         "smooth bump": lambda x: 1.2 * np.exp(-2 * (x - 2)**2) + 0.15 * x - 0.4,
         "near-step": lambda x: 0.8 * np.tanh(6 * (x - 2.5))}[FUNCTION]
rng = np.random.default_rng(SEED)
x = np.sort(rng.uniform(0, 5, N))
y = TRUTH(x) + rng.normal(0, NOISE, N)


def bspline_basis(x, knots, degree):
    """Cox-de Boor recursion: start from boxes (degree 0) and blend neighbours once per degree."""
    x = x[:, None]
    B = ((x >= knots[:-1]) & (x < knots[1:])).astype(float)
    for d in range(1, degree + 1):
        rising = (x - knots[:-d - 1]) / (knots[d:-1] - knots[:-d - 1])
        falling = (knots[d + 1:] - x) / (knots[d + 1:] - knots[1:-d])
        B = rising * B[:, :-1] + falling * B[:, 1:]
    return B                                             # one row per x, one column per bump


# equally spaced knots on [0, 5], continued by DEGREE knots on both sides
knots = np.arange(-DEGREE, KNOT_INTERVALS + DEGREE + 1) * 5 / KNOT_INTERVALS
B = bspline_basis(x, knots, DEGREE)
K = B.shape[1]
D2 = np.diff(np.eye(K), 2, axis=0)                       # second differences: rows like [1, -2, 1]


def fit(lam):
    """Penalised least squares; returns coefficients, effective degrees of freedom, RSS and GCV."""
    A = B.T @ B + lam * D2.T @ D2 + 1e-9 * np.eye(K)
    beta = np.linalg.solve(A, B.T @ y)
    edf = np.trace(np.linalg.solve(A, B.T @ B))          # trace of the matrix that turns y into the fit
    rss = np.sum((y - B @ beta)**2)
    return beta, edf, rss, N * rss / (N - edf)**2


# --- compute ------------------------------------------------------------
beta, edf, rss, gcv = fit(10**LOG_LAMBDA)
log_lambdas = np.arange(-4, 5.05, 0.1)
curve = np.array([fit(10**v)[1:] for v in log_lambdas])  # columns: edf, RSS, GCV
best = int(np.argmin(curve[:, 2]))
best_beta = fit(10**log_lambdas[best])[0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "gcv"], ["fit", "edf"]], figsize=(11.5, 5.4), width_ratios=[2, 1],
                             layout="constrained")
left = ax["fit"]
g = np.linspace(0, 5 - 1e-9, 400)
bumps = bspline_basis(g, knots, DEGREE)
base = min(y.min(), (bumps * beta).min() - 0.2) - 0.8
left.plot(g, bumps * beta + base, lw=1.2, alpha=0.7)     # each bump times its coefficient
left.text(0.05, base + 1.02 * (bumps * beta).max(), "bumps βⱼBⱼ(x), shifted down: their sum is the fit",
          fontsize=8.5, color="0.4", va="bottom")
for k in knots[(knots > -1e-9) & (knots < 5 + 1e-9)]:
    left.axvline(k, color="0.9", lw=1, zorder=0)
left.scatter(x, y, s=12, color="0.65", label="data")
left.plot(g, TRUTH(g), "--", color="C2", label="true function")
left.plot(g, bumps @ beta, color="C0", lw=3, label=f"spline fit, λ = 10^{LOG_LAMBDA:g}")
left.plot(g, bumps @ best_beta, color="C1", lw=1.3, label=f"best λ by GCV, 10^{log_lambdas[best]:.1f}")
left.grid(False)
left.set(title=f"{FUNCTION}: {K} basis functions (grey lines = knots)", xlabel="x", ylabel="y",
         xlim=(0, 5), ylim=(None, y.max() + 0.9))
left.legend(loc="upper right", ncols=2)

for key, column, title in [("gcv", 2, "GCV score (estimates the test error)"), ("edf", 0, "effective degrees of freedom")]:
    ax[key].plot(log_lambdas, curve[:, column], color="0.4", lw=2)
    ax[key].axvline(LOG_LAMBDA, color="C0", lw=2, label="chosen λ")
    ax[key].axvline(log_lambdas[best], color="C1", lw=2, ls="--", label="best λ by GCV")
    ax[key].set(title=title, xlabel="log₁₀ λ")
ax["gcv"].legend(loc="upper left", frameon=True)

print(f"basis functions         {K}")
for name, row in [(f"λ = 10^{LOG_LAMBDA:g}", (edf, rss, gcv)), (f"best λ = 10^{log_lambdas[best]:.1f}", curve[best])]:
    print(f"{name:<24}effective d.o.f. {row[0]:.2f}, RSS {row[1]:.2f}, GCV {row[2]:.4f}")
plt.show()
