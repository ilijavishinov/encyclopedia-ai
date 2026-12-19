"""Elastic net & regularization paths.

Fits a penalized regression for a whole range of penalties by coordinate descent
and shows how each coefficient grows from zero, and which penalty predicts best.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MIX = 1.0       # alpha: 1 = lasso, 0 = ridge, between = elastic net
LOG_LAMBDA = None  # penalty (log10) for the printed coefficients; None = best by cross-validation
RHO = 0.95      # correlation inside the group x1, x2, x3
NOISE = 2.5
N = 60
FOLDS = 10
SEED = 11

# x1..x3 are near-copies of one hidden factor, x4 and x5 are independent and useful, the rest is noise
TRUE = np.array([1, 1, 1, 1.5, -1, 0, 0, 0, 0, 0, 0, 0])
P = len(TRUE)
log_lambdas = np.linspace(-2.5, 1, 71)


def simulate(rng):
    X = rng.normal(size=(N, P))
    X[:, :3] = np.sqrt(RHO) * rng.normal(size=(N, 1)) + np.sqrt(1 - RHO) * X[:, :3]
    return X, X @ TRUE + rng.normal(0, NOISE, N)


def fit_path(X, y):
    """Coefficients and intercepts for every penalty, from the largest to the smallest."""
    mean, sd = X.mean(0), X.std(0)
    Z = (X - mean) / sd                       # the penalty must treat all features alike
    gram, c = Z.T @ Z / len(y), Z.T @ (y - y.mean()) / len(y)
    beta, path = np.zeros(P), np.zeros((len(log_lambdas), P))
    for i in reversed(range(len(log_lambdas))):
        lam = 10**log_lambdas[i]
        for _ in range(2000):                 # warm start: beta still holds the previous solution
            largest_change = 0
            for j in range(P):
                z = c[j] - gram[j] @ beta + beta[j]          # what feature j could still explain
                new = np.sign(z) * max(abs(z) - lam * MIX, 0) / (1 + lam * (1 - MIX))
                largest_change = max(largest_change, abs(new - beta[j]))
                beta[j] = new
            if largest_change < 1e-6:
                break
        path[i] = beta / sd
    return path, y.mean() - path @ mean


def cross_validate(X, y):
    errors = []
    for fold in range(FOLDS):
        test = np.arange(N) % FOLDS == fold
        path, intercept = fit_path(X[~test], y[~test])
        errors.append(((y[test] - intercept[:, None] - path @ X[test].T)**2).mean(1))
    errors = np.array(errors)
    return errors.mean(0), errors.std(0, ddof=1) / np.sqrt(FOLDS)


# --- compute ------------------------------------------------------------
X, y = simulate(np.random.default_rng(SEED))
path, intercept = fit_path(X, y)
cv, cv_se = cross_validate(X, y)
i_min = cv.argmin()
i_1se = np.flatnonzero(cv <= cv[i_min] + cv_se[i_min]).max()     # simplest model within one standard error

# exact error on new data, because we know how the data are made
cov = np.eye(P)
cov[:3, :3] = np.where(np.eye(3) == 1, 1, RHO)
miss = path - TRUE
new_data_error = NOISE**2 + intercept**2 + np.einsum("ij,jk,ik->i", miss, cov, miss)
chosen = i_min if LOG_LAMBDA is None else abs(log_lambdas - LOG_LAMBDA).argmin()

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.5, 1], sharex=True,
                                  layout="constrained")
top.plot(log_lambdas, path[:, 5:], color="0.65", lw=1)
for j, (color, style) in enumerate([("C0", "-"), ("C0", "--"), ("C0", ":"), ("C1", "-"), ("C2", "-")]):
    top.plot(log_lambdas, path[:, j], style, color=color, lw=2.2, label=f"x{j + 1} (true {TRUE[j]:g})")
top.plot([], [], color="0.65", label="noise features (true 0)")
top.set(title=f"coefficient paths, mixing {MIX}", ylabel="coefficient")
top.legend()

bottom.fill_between(log_lambdas, cv - cv_se, cv + cv_se, color="C3", alpha=0.2)
bottom.plot(log_lambdas, cv, color="C3", label=f"{FOLDS}-fold cross-validation ± 1 SE")
bottom.plot(log_lambdas, new_data_error, color="C6", label="exact error on new data")
bottom.set(xlabel="log10 of the penalty (strong penalty on the right)", ylabel="squared error")
for ax in (top, bottom):
    ax.axvline(log_lambdas[chosen], color="k", ls="--", lw=1)
    ax.axvline(log_lambdas[i_1se], color="C3", ls=":", lw=1.2)
bottom.legend(loc="upper left")

for name, i in [("chosen", chosen), ("1-SE rule", i_1se)]:
    print(f"{name:<10} log10 lambda {log_lambdas[i]:.2f}: {(path[i] != 0).sum()} of {P} features, "
          f"error on new data {new_data_error[i]:.2f}")
print(f"group x1, x2, x3 at the chosen penalty: {np.round(path[chosen, :3], 2)}  (true 1, 1, 1)")
print(f"best possible error (noise variance): {NOISE**2:.2f}")
plt.show()
