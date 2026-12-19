"""AIC, BIC and model selection.

Fits polynomials of growing degree to data from a cubic and lets three
information criteria decide how many parameters are worth their price.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 30              # sample size, 10 to 800
NOISE = 0.25        # standard deviation of the noise, 0.05 to 1
DEGREE_DRAWN = 3    # fit shown in the top plot, 0 to 10
SEED = 2
MAX_DEGREE = 10
TRUE_DEGREE = 3


def truth(x):
    return 1.2 * x**3 - 0.9 * x + 0.1


def sample(rng):
    x = rng.uniform(-1, 1, N)
    return x, truth(x) + rng.normal(0, NOISE, N)


def fit(x, y, degree):
    V = x[:, None] ** np.arange(degree + 1)
    return np.linalg.solve(V.T @ V + 1e-9 * np.eye(degree + 1), V.T @ y)


def predict(w, x):
    return x[:, None] ** np.arange(len(w)) @ w


def criteria(x, y, degree):
    rss = np.sum((y - predict(fit(x, y, degree), x)) ** 2)
    misfit = N * np.log(2 * np.pi * rss / N) + N      # -2 log(maximised Gaussian likelihood)
    k = degree + 2                                    # coefficients + intercept + noise variance
    aic = misfit + 2 * k
    aicc = aic + 2 * k * (k + 1) / max(1, N - k - 1)  # small-sample correction
    bic = misfit + np.log(N) * k
    return misfit, aic, aicc, bic


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x, y = sample(rng)
degrees = np.arange(min(MAX_DEGREE, N - 3) + 1)       # needs more points than parameters
values = np.array([criteria(x, y, d) for d in degrees]).T
misfit, aic, aicc, bic = values - values[0].min()     # only differences matter, so start at 0

# one sample is luck: how often does each criterion find the true degree?
picks = np.array([np.argmin([criteria(*new, d)[1:] for d in degrees], axis=0)
                  for new in (sample(rng) for _ in range(300))])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[1, 1.3], layout="constrained")
grid = np.linspace(-1, 1, 200)
top.scatter(x, y, s=16, color="0.6", label=f"{N} data points")
top.plot(grid, truth(grid), "--", color="C2", lw=1.8, label="true cubic")
top.plot(grid, predict(fit(x, y, DEGREE_DRAWN), grid), color="C0", lw=2.4, label=f"degree-{DEGREE_DRAWN} fit")
top.set(title="data and fit", xlabel="x", ylabel="y", xlim=(-1, 1), ylim=(-2, 2))
top.legend(loc="upper left", ncols=3)

bottom.plot(degrees, misfit, "--", color="0.6", lw=2, label="−2 log L (fit only, never rises)")
for name, values, style, color in [("AIC", aic, "-", "C0"), ("AICc", aicc, ":", "C0"),
                                   ("BIC", bic, "-", "C1")]:
    bottom.plot(degrees, values, style, color=color, lw=2, label=name)
    if name != "AICc":
        bottom.plot(values.argmin(), values.min(), "o", color=color, ms=9)
bottom.set(title="misfit plus complexity tax (dots = minimum)", xlabel="polynomial degree",
           ylabel="value − smallest −2 log L", xticks=degrees,
           ylim=(-2, min(1.1 * bic[0] + 10, max(aicc.max(), bic.max())) + 2))
bottom.legend(loc="upper center")

print(f"n = {N}, noise sd {NOISE}, true degree {TRUE_DEGREE}")
print(f"price per parameter: AIC 2, BIC log n = {np.log(N):.2f}")
print("        picks degree   in 300 new samples: too small / exactly 3 / too large")
for name, values, p in zip(["AIC", "AICc", "BIC"], [aic, aicc, bic], picks.T):
    print(f"{name:<8}{values.argmin():>6}{np.mean(p < TRUE_DEGREE):>33.0%}{np.mean(p == TRUE_DEGREE):>14.0%}"
          f"{np.mean(p > TRUE_DEGREE):>12.0%}")
plt.show()
