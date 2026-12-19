"""Learning curves & validation curves: more data or a better model?

Fits polynomials to noisy samples of one curved function. The learning curve varies the number of
training points at a fixed degree, the validation curve varies the degree at a fixed number.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DEGREE = 3       # model complexity (0 to 12)
N_TRAIN = 40     # training size used in the validation curve
NOISE = 0.25     # noise standard deviation; its square is the error floor
SEED = 1
MAX_DEGREE = 12
REPEATS = 16     # independent training sets per point of a curve
N_VALIDATION = 400

rng = np.random.default_rng(SEED)
sizes = np.round(8 * 2 ** (np.arange(16) * 7 / 15)).astype(int)   # 8 to 1024, evenly spaced on a log axis
degrees = np.arange(MAX_DEGREE + 1)


def truth(x):
    """A wave plus a step: no low-degree polynomial can follow it."""
    return 0.9 * np.sin(2.4 * np.pi * x) + 0.4 * x + 0.5 * np.tanh((x - 0.62) / 0.04)


def features(x, degree):
    """Chebyshev polynomials: they span the same functions as 1, x, x², ... but stay well conditioned."""
    return np.polynomial.chebyshev.chebvander(2 * x - 1, degree)


def fit(x, y, degree):
    """Least squares; the tiny ridge keeps it solvable when there are fewer points than coefficients."""
    B = features(x, degree)
    return np.linalg.solve(B.T @ B + 1e-7 * (len(x) + 1) * np.eye(degree + 1), B.T @ y)


def mse(w, x, y):
    return np.mean((y - features(x, len(w) - 1) @ w) ** 2)


def sample(n):
    x = rng.uniform(size=n)
    return x, truth(x) + NOISE * rng.normal(size=n)


# --- compute ------------------------------------------------------------
pools = [sample(sizes[-1]) for _ in range(REPEATS)]   # a smaller training set is the first n points of a pool
validation = sample(N_VALIDATION)


def errors(n, degree):
    """(training MSE, validation MSE) for every repeat."""
    fits = [(fit(x[:n], y[:n], degree), x[:n], y[:n]) for x, y in pools]
    return [[mse(w, x, y), mse(w, *validation)] for w, x, y in fits]


learning = np.array([errors(n, DEGREE) for n in sizes])       # (sizes, repeats, 2)
complexity = np.array([errors(N_TRAIN, d) for d in degrees])  # (degrees, repeats, 2)

# bias² = what is left of the truth after the best fit to endless noise-free data
grid = np.linspace(0, 1, 400)
bias2 = mse(fit(grid, truth(grid), DEGREE), grid, truth(grid))
floor = NOISE**2
train, val = np.median(complexity[DEGREE], axis=0)
gap = val - train
best = np.median(complexity[:, :, 1], axis=1).argmin()
if gap > max(0.5 * floor, bias2):
    diagnosis = "high variance: the gap dominates, so more data or a simpler model"
elif bias2 > 0.5 * floor:
    diagnosis = "high bias: the curves meet above the floor, so more capacity"
else:
    diagnosis = "close to the noise floor: good fit"

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8.5), layout="constrained")
for ax, x, errs in [(top, sizes, learning), (bottom, degrees, complexity)]:
    for i, name in enumerate(["training error", "validation error"]):
        low, mid, high = np.quantile(errs[:, :, i], [0.25, 0.5, 0.75], axis=1)
        ax.fill_between(x, low, high, color=f"C{i}", alpha=0.2)
        ax.plot(x, mid, color=f"C{i}", lw=2.4, marker=".", label=f"{name} (median, middle half)")
    ax.axhline(floor, color="0.5", ls="--", label="noise floor σ²")
    highest = np.median(errs[:11, :, 1] if ax is bottom else errs[:, :, 1], axis=1).max()
    ax.set(yscale="log", ylabel="mean squared error", ylim=(floor / 8, np.clip(1.4 * highest, floor * 6, floor * 300)))

top.axhline(floor + bias2, color="C1", ls=":", lw=2, label="σ² + bias² (limit for endless data)")
top.axvline(N_TRAIN, color="0.5", ls=":", lw=1)
top.set(title=f"learning curve, degree {DEGREE}", xlabel="training set size n", xscale="log")
top.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
top.legend(loc="lower right", ncols=2)
bottom.plot(best, np.median(complexity[best, :, 1]), "o", ms=13, mfc="none", mec="k", mew=2, label=f"best degree ({best})")
bottom.axvline(DEGREE, color="k", ls="--", label=f"selected degree ({DEGREE})")
bottom.set(title=f"validation curve, n = {N_TRAIN}", xlabel="polynomial degree", xticks=degrees)
bottom.legend(loc="lower right", ncols=2, frameon=True, edgecolor="none")

print(f"degree {DEGREE}, n = {N_TRAIN} (medians of {REPEATS} training sets)")
print(f"training MSE       {train:.3f}")
print(f"validation MSE     {val:.3f}   gap {gap:.3f}")
print(f"bias² (n → ∞)      {bias2:.3f}")
print(f"noise floor σ²     {floor:.4f}")
print(f"best degree        {best}")
print(f"at n = {sizes[-1]}        training {np.median(learning[-1, :, 0]):.3f}, validation {np.median(learning[-1, :, 1]):.3f}")
print(f"diagnosis          {diagnosis}")
plt.show()
