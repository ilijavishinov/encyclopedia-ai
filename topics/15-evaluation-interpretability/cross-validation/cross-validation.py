"""K-fold cross-validation.

Chooses the degree of a polynomial by cross-validation and compares the
estimate with the training error and the true test error.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 40           # data points
FOLDS = 5        # 2 ... N (N = leave-one-out)
NOISE = 0.3      # standard deviation of the noise in y
DEGREE = 3       # degree drawn in the top plot, 0 to 12
SEED = 6
MAX_DEGREE = 12


def truth(x):
    return 0.9 * np.sin(2 * np.pi * 0.9 * x) + 0.3 * x


def powers(x, degree):
    return (2 * x[:, None] - 1) ** np.arange(degree + 1)


def fit(x, y, degree):
    """Least squares. The tiny ridge only matters when there are more terms than points."""
    V = powers(x, degree)
    w = np.linalg.solve(V.T @ V + 1e-8 * np.eye(degree + 1), V.T @ y)
    return lambda x_new: powers(x_new, degree) @ w


def squared_error(y, prediction):
    return np.minimum((y - prediction) ** 2, 25)    # cap, so that one wild extrapolation cannot dominate


def cross_validate(x, y, fold, degree):
    """Every fold is the test set once. Returns the mean fold error and its standard error."""
    errors = []
    for k in range(fold.max() + 1):
        test = fold == k
        model = fit(x[~test], y[~test], degree)     # never sees fold k
        errors.append(squared_error(y[test], model(x[test])).mean())
    return np.mean(errors), np.std(errors, ddof=1) / np.sqrt(len(errors))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = rng.uniform(0, 1, N)
y = truth(x) + rng.normal(0, NOISE, N)
K = min(FOLDS, N)
fold = rng.permutation(np.arange(N) % K)            # shuffled labels 0..K-1, equal sizes up to one point

grid = np.linspace(0, 1, 200)
degrees = np.arange(MAX_DEGREE + 1)
cv, se = np.array([cross_validate(x, y, fold, d) for d in degrees]).T
models = [fit(x, y, d) for d in degrees]            # the final models use all the data
train = np.array([np.mean((y - m(x)) ** 2) for m in models])
test = np.array([squared_error(truth(grid), m(grid)).mean() + NOISE**2 for m in models])

best = cv.argmin()
one_se = np.flatnonzero(cv <= cv[best] + se[best])[0]   # simplest model within one SE of the best

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), layout="constrained")
for k in range(K) if K <= 8 else []:
    top.scatter(x[fold == k], y[fold == k], s=32, color=f"C{k}", edgecolor="white", label=f"fold {k + 1}")
if K > 8:
    top.scatter(x, y, s=32, color="C0", edgecolor="white", label=f"data ({K} folds)")
top.plot(grid, models[DEGREE](grid), "k", lw=2, label=f"degree-{DEGREE} fit on all data")
top.set(title="data coloured by fold", xlabel="x", ylabel="y", xlim=(0, 1), ylim=(-2, 2))
top.legend(loc="upper right", ncols=2)

name = "leave-one-out" if K == N else f"{K}-fold"
bottom.plot(degrees, train, color="C0", lw=2, label="training error")
bottom.errorbar(degrees, cv, se, color="C1", lw=2.4, elinewidth=1.5, marker="o", ms=5,
                label=f"{name} CV error ± 1 SE")
bottom.plot(degrees, test, "k--", lw=2, label="true test error")
bottom.plot(best, cv[best], "o", color="C1", ms=10, label="CV minimum")
bottom.plot(one_se, cv[one_se], "o", color="k", ms=14, mfc="none", mew=2, label="one-SE choice")
bottom.set(title="error vs model complexity", xlabel="polynomial degree", ylabel="mean squared error",
           xticks=degrees, ylim=(0, min(3, 1.15 * (cv + se)[:9].max())))
bottom.legend(loc="upper center", ncols=2)

print(f"{name} cross-validation on {N} points: {K} fits per degree")
print("degree   training   CV ± SE           true test error")
for d in range(9):
    print(f"{d:>4}     {train[d]:.3f}      {cv[d]:.3f} ± {se[d]:.3f}     {test[d]:.3f}")
print(f"CV-best degree {best}, one-SE degree {one_se}, truly best degree {test.argmin()}")
plt.show()
