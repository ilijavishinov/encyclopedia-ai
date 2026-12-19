"""Regularization: ridge and lasso on a polynomial.

Fits a high-degree polynomial to a few noisy points and shows what an L2 or L1
penalty does to the curve, the coefficients and the error on new data.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DEGREE = 12          # 0 .. 15
LOG_LAMBDA = -6.0    # log10 of the penalty strength, -8 .. 2
PENALTY = "ridge"    # ridge, lasso
NOISE = 0.3          # standard deviation of the noise, 0.05 .. 1
N = 16               # training points, 5 .. 60
SEED = 14


def truth(x):
    return np.sin(2.6 * x) + 0.3 * x


rng = np.random.default_rng(SEED)
x, x_test = rng.uniform(-1, 1, N), rng.uniform(-1, 1, 200)
y = truth(x) + rng.normal(0, NOISE, N)
y_test = truth(x_test) + rng.normal(0, NOISE, 200)


def powers(x):
    return np.asarray(x)[:, None] ** np.arange(1, DEGREE + 1)


def ridge(X, y, strength):
    """min |y - X beta|^2 + strength * sum(beta^2): one linear system."""
    return np.linalg.solve(X.T @ X + (strength + 1e-12) * np.eye(X.shape[1]), X.T @ y)


def lasso(X, y, strength, sweeps=400):
    """min 1/2 |y - X beta|^2 + strength * sum(|beta|): coordinate descent with soft-thresholding."""
    beta, residual, size = np.zeros(X.shape[1]), y.copy(), np.sum(X**2, axis=0)
    for _ in range(sweeps):
        biggest_change = 0
        for j in range(len(beta)):
            rho = X[:, j] @ residual + size[j] * beta[j]     # fit of feature j to what the others leave over
            new = np.sign(rho) * max(abs(rho) - strength, 0) / size[j]
            residual -= X[:, j] * (new - beta[j])
            biggest_change = max(biggest_change, abs(new - beta[j]))
            beta[j] = new
        if biggest_change < 1e-7:
            break
    return beta


def fit(lam):
    """Centre the data so that the intercept is not penalised. λ is per data point, hence the factor N."""
    X, centre = powers(x), powers(x).mean(0)
    beta = {"ridge": ridge, "lasso": lasso}[PENALTY](X - centre, y - y.mean(), lam * N)
    return y.mean() - centre @ beta, beta


def rmse(model, x, y):
    intercept, beta = model
    return np.sqrt(np.mean((y - intercept - powers(x) @ beta)**2))


# --- compute ------------------------------------------------------------
model = fit(10**LOG_LAMBDA)
log_lambdas = np.linspace(-8, 2, 36)
models = [fit(10**v) for v in log_lambdas]
train_error = [rmse(m, x, y) for m in models]
test_error = [rmse(m, x_test, y_test) for m in models]
best = int(np.argmin(test_error))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["coef", "error"]], figsize=(10, 7), height_ratios=[1.3, 1],
                             layout="constrained")
g = np.linspace(-1, 1, 400)
ax["fit"].scatter(x_test[:60], y_test[:60], s=10, color="0.8", label="some test points")
ax["fit"].plot(g, truth(g), "--", color="0.45", label="true function")
for m, color, width, name in [(models[best], "C2", 1.5, f"best λ for the test data (10^{log_lambdas[best]:.1f})"),
                              (model, "C0", 2.5, f"degree {DEGREE}, {PENALTY}, λ = 10^{LOG_LAMBDA:g}")]:
    ax["fit"].plot(g, m[0] + powers(g) @ m[1], color=color, lw=width, label=name)
ax["fit"].scatter(x, y, s=40, color="C1", edgecolor="white", zorder=3, label="training points")
ax["fit"].set(title="the fitted curve", xlabel="x", ylabel="y", ylim=(-2.2, 2.2))
ax["fit"].legend(loc="upper left", ncols=2, frameon=True)

ax["coef"].bar(range(DEGREE + 1), np.r_[model[0], model[1]], 0.7, color="C6")
ax["coef"].axhline(0, color="0.6", lw=1)
ax["coef"].set_yscale("symlog", linthresh=1)
ax["coef"].set(title="coefficient of xʲ (log scale beyond ±1)", xlabel="power j", xticks=range(DEGREE + 1))
ax["error"].plot(log_lambdas, train_error, color="C1", lw=2, label="training")
ax["error"].plot(log_lambdas, test_error, "--", color="C0", lw=2, label="test")
ax["error"].axhline(NOISE, color="0.5", ls=":", label="noise level")
ax["error"].axvline(LOG_LAMBDA, color="0.4", lw=1)
top = 1.1 * min(3, max(test_error + train_error))
ax["error"].set(title="error (RMSE) for every λ", xlabel="log₁₀ λ", ylim=(0, top))
ax["error"].legend(loc="upper right", frameon=True)

print(f"{PENALTY}, degree {DEGREE}, λ = 10^{LOG_LAMBDA:g}")
print(f"training RMSE      {rmse(model, x, y):.3f}")
print(f"test RMSE          {rmse(model, x_test, y_test):.3f} (noise level {NOISE})")
size = abs(model[1])
print(f"nonzero βⱼ         {np.sum(size > 1e-9)} of {DEGREE}, largest |βⱼ| {max(size, default=0):.3g}")
print(f"best λ for test    10^{log_lambdas[best]:.1f}, test RMSE {test_error[best]:.3f}, "
      f"{np.sum(abs(models[best][1]) > 1e-9)} nonzero βⱼ")
plt.show()
