"""Adjusted & out-of-sample R².

Adds useless predictors to a regression one by one. In-sample R² can only rise; adjusted R² stays
level on average; predicted (leave-one-out) and out-of-sample R² show the real damage.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOISE_PREDICTORS = 10   # useless predictors in the model shown in the lower plot
N = 40                  # training points (20 to 80)
TRUE_R2 = 0.3           # true R² of the one real predictor (0 to 0.8)
SEED = 12
REPEATS = 24            # samples averaged in the upper plot
N_TEST = 120

rng = np.random.default_rng(SEED)
most = N - 4                                   # largest number of noise predictors tried
shown = min(NOISE_PREDICTORS, most)


def one_sample():
    """Fit the nested models with 0, 1, ..., most noise predictors. Returns the four R² and the predictions."""
    beta = np.sqrt(TRUE_R2 / (1 - TRUE_R2))
    X, X_test = [np.c_[np.ones(m), rng.normal(size=(m, most + 1))] for m in (N, N_TEST)]   # 1, real, noise ...
    y, y_test = [A[:, 1] * beta + rng.normal(size=len(A)) for A in (X, X_test)]

    # With X = Q R the columns of Q are orthogonal, so each added predictor contributes one separate
    # term: running sums along the columns give the fits of ALL nested models at once.
    Q, R = np.linalg.qr(X)
    Q_test = X_test @ np.linalg.inv(R)
    fitted = np.cumsum(Q * (Q.T @ y), axis=1)[:, 1:]
    predicted = np.cumsum(Q_test * (Q.T @ y), axis=1)[:, 1:]
    leverage = np.cumsum(Q**2, axis=1)[:, 1:]  # diagonal of the hat matrix

    p = np.arange(1, most + 2)                 # predictors without the intercept
    total = np.sum((y - y.mean()) ** 2)
    residual = y[:, None] - fitted
    r2 = 1 - np.sum(residual**2, axis=0) / total
    adjusted = 1 - (1 - r2) * (N - 1) / (N - p - 1)
    press = np.sum((residual / (1 - leverage)) ** 2, axis=0)   # leave-one-out errors without refitting
    out = np.sum((y_test[:, None] - predicted) ** 2, axis=0) / np.sum((y_test - y.mean()) ** 2)
    scores = np.array([r2, adjusted, 1 - press / total, 1 - out])
    return scores, (fitted[:, shown], y), (predicted[:, shown], y_test)


# --- compute ------------------------------------------------------------
one, train, test = one_sample()
many = np.array([one_sample()[0] for _ in range(REPEATS)])     # (samples, 4 scores, models)
NAMES = ["in-sample R²", "adjusted R²", "predicted R² (leave-one-out)", "out-of-sample R²"]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9), height_ratios=[1.2, 1], layout="constrained")
added = np.arange(most + 1)
for i, (name, color) in enumerate(zip(NAMES, ["C0", "C2", "C6", "C1"])):
    top.fill_between(added, *np.quantile(many[:, i], [0.25, 0.75], axis=0), color=color, alpha=0.13)
    top.plot(added, many[:, i].mean(0), color=color, lw=2.4, label=name)
top.plot(added, (added + 1) / (N - 1), ":", color="0.4", label="p/(n−1): expected R² of pure noise")
top.axhline(0, color="0.5", lw=1)
top.axvline(shown, color="k", ls="--", lw=1.2)
top.set(title=f"mean of {REPEATS} samples (bands: middle half), n = {N}, true R² = {TRUE_R2}",
        xlabel="noise predictors added", ylabel="R²", ylim=(-1.05, 1.05), xlim=(0, most))
top.legend(loc="lower left", frameon=True, edgecolor="none")

edge = np.clip(1.05 * max(abs(np.concatenate([*train, *test]))), 2.5, 8)
bottom.plot([-edge, edge], [-edge, edge], "--", color="0.6", label="perfect prediction")
bottom.plot(*test, ".", color="C1", ms=7, alpha=0.6, label="new test points")
bottom.plot(*train, "o", color="C0", ms=5, mec="white", label=f"training points (n = {N})")
bottom.set(title=f"one sample, {shown} noise predictors", xlabel="predicted y", ylabel="actual y",
           xlim=(-edge, edge), ylim=(-edge, edge))
bottom.legend(loc="upper left")

print(f"n = {N}, {shown} noise predictors + 1 real one{'one sample':>20}{f'mean of {REPEATS}':>13}")
for i, name in enumerate(NAMES):
    print(f"{name:<41}{one[i, shown]:>18.3f}{many[:, i, shown].mean():>13.3f}")
columns = np.linspace(0, 0.9 * most, 7).astype(int)
print(f"\nmean of {REPEATS} samples at     " + "".join(f"{k:>8}" for k in columns) + "  noise predictors")
for i, name in enumerate(NAMES):
    print(f"{name:<29}" + "".join(f"{v:>8.2f}" for v in many[:, i].mean(0)[columns]))
plt.show()
