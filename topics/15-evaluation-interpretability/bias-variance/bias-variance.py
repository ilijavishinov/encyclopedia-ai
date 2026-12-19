"""Bias-variance trade-off.

Fits the same polynomial model to many independent training sets and splits
the expected test error into bias squared, variance and noise.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DEGREE = 3           # polynomial degree shown in the top plot, 0 to 12
N = 20               # points in each training set
NOISE = 0.3          # standard deviation of the noise in y
TRAINING_SETS = 30   # how many training sets are drawn
SEED = 4
MAX_DEGREE = 12


def truth(x):
    return 0.9 * np.sin(2 * np.pi * 0.9 * x)


def powers(x, degree):
    """Columns 1, z, z^2, ... with x in [0, 1] rescaled to z in [-1, 1]."""
    return (2 * x[..., None] - 1) ** np.arange(degree + 1)


def fit_all(X, Y, degree, grid):
    """Least-squares fit for every training set (row of X, Y); predictions on the grid."""
    V = powers(X, degree)                         # (sets, points, degree + 1)
    Vt = V.swapaxes(1, 2)
    tiny = 1e-8 * np.eye(degree + 1)              # keeps the system solvable if degree >= N
    w = np.linalg.solve(Vt @ V + tiny, Vt @ Y[..., None])
    fits = (powers(grid, degree) @ w)[..., 0]     # (sets, grid points)
    return np.clip(fits, -5, 5)                   # one wild fit should not hide everything else


def decompose(fits, target):
    average_fit = fits.mean(0)
    bias2 = np.mean((average_fit - target) ** 2)  # average fit vs truth, averaged over x
    variance = np.mean(fits.var(0))               # spread of the fits, averaged over x
    return average_fit, bias2, variance


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = rng.uniform(0, 1, (TRAINING_SETS, N))
Y = truth(X) + rng.normal(0, NOISE, X.shape)
grid = np.linspace(0, 1, 80)

fits = fit_all(X, Y, DEGREE, grid)
average_fit, bias2, variance = decompose(fits, truth(grid))

degrees = np.arange(MAX_DEGREE + 1)
curve = np.array([decompose(fit_all(X, Y, d, grid), truth(grid))[1:] for d in degrees])
total = curve.sum(1) + NOISE**2

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[3, 2], layout="constrained")
top.plot(grid, fits.T, color="C0", lw=1, alpha=0.3)
top.plot([], [], color="C0", lw=1, label="individual fits (one per training set)")
top.plot(grid, average_fit, color="C1", lw=3, label="average fit")
top.plot(grid, truth(grid), "--", color="C2", lw=2.2, label="true f(x)")
top.set(title=f"degree {DEGREE}, {TRAINING_SETS} training sets of {N} points", xlabel="x", ylabel="y",
        xlim=(0, 1), ylim=(-2, 2))
top.legend(loc="upper right")

bottom.axhline(NOISE**2, color="0.6", ls="--", label="noise floor σ²")
bottom.plot(degrees, curve[:, 0], color="C3", lw=2, label="bias²")
bottom.plot(degrees, curve[:, 1], color="C4", lw=2, label="variance")
bottom.plot(degrees, total, "k", lw=2.4, label="expected test MSE = bias² + variance + σ²")
bottom.plot(DEGREE, total[DEGREE], "ko", ms=8)
bottom.set(title="error vs model complexity", xlabel="polynomial degree", ylabel="squared error",
           xticks=degrees, ylim=(0, max(0.3, min(3, 1.05 * total.max(), 1.6 * total[:8].max()))))
bottom.legend(loc="upper left", bbox_to_anchor=(0.08, 1))

print(f"degree {DEGREE}, n = {N}, noise sd {NOISE}")
print(f"bias²               {bias2:.4f}")
print(f"variance            {variance:.4f}")
print(f"noise σ²            {NOISE**2:.4f}")
print(f"expected test MSE   {bias2 + variance + NOISE**2:.4f}")
print(f"best degree         {total.argmin()}")
# The average of a finite number of fits still wobbles, so bias² is overstated by about this much:
print(f"averaging error in bias² (variance / sets)  {variance / TRAINING_SETS:.4f}")
plt.show()
