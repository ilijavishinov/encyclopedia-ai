"""Generalized linear models fitted by IRLS.

One algorithm, iteratively reweighted least squares, fits Poisson, logistic and
ordinary regression. Shows the fit step by step next to the plain OLS line.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, xlogy

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "poisson"  # poisson (log link), bernoulli (logit link), gaussian (identity link)
TRUE_B0 = -0.5      # -2 .. 2
TRUE_B1 = 0.7       # -1.5 .. 1.5
N = 80              # 10 .. 300
STEPS = 25          # at most this many IRLS steps
SEED = 3

rng = np.random.default_rng(SEED)

# each family: inverse link μ(η), slope of the link g'(μ), variance V(μ), deviance, random data with mean μ
FAMILIES = {
    "poisson": (lambda eta: np.exp(np.clip(eta, -300, 300)), lambda mu: 1 / mu, lambda mu: mu,
                lambda y, eta, mu: 2 * np.sum(xlogy(y, y) - y * eta - y + mu), rng.poisson),
    "bernoulli": (lambda eta: np.clip(expit(eta), 1e-12, 1 - 1e-12), lambda mu: 1 / (mu * (1 - mu)), lambda mu: mu * (1 - mu),
                  lambda y, eta, mu: 2 * np.sum(np.logaddexp(0, eta) - y * eta),
                  lambda mu: rng.binomial(1, mu)),
    "gaussian": (lambda eta: eta, np.ones_like, np.ones_like,
                 lambda y, eta, mu: np.sum((y - mu)**2), lambda mu: rng.normal(mu, 1)),
}
inverse_link, link_slope, variance, family_deviance, draw = FAMILIES[FAMILY]

x = rng.uniform(-2, 4, N)
X = np.c_[np.ones(N), x]
y = draw(inverse_link(X @ [TRUE_B0, TRUE_B1])).astype(float)


def deviance(beta):
    """Twice the log-likelihood lost compared with a model that predicts every point exactly."""
    eta = X @ beta
    return family_deviance(y, eta, inverse_link(eta))


def irls_step(beta):
    eta = X @ beta
    mu = inverse_link(eta)
    slope = link_slope(mu)
    z = eta + (y - mu) * slope                        # working response: the data, moved to the η scale
    w = 1 / (variance(mu) * slope**2)                 # working weight: precise points count more
    new = np.linalg.solve(X.T * w @ X, X.T * w @ z)   # weighted least squares
    while deviance(new) > deviance(beta) * (1 + 1e-9) + 1e-9 and not np.allclose(new, beta):
        new = (new + beta) / 2                        # a full step can overshoot: halve it
    return new


# --- fit ----------------------------------------------------------------
path = [np.zeros(2)]
for _ in range(STEPS):
    path.append(irls_step(path[-1]))
    if abs(path[-1] - path[-2]).max() < 1e-8:
        break
beta = path[-1]
ols = np.linalg.lstsq(X, y, rcond=None)[0]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=[1.7, 1], layout="constrained")
g = np.linspace(-2.2, 4.2, 200)
G = np.c_[np.ones(200), g]
jitter = rng.uniform(-0.03, 0.03, N) if FAMILY == "bernoulli" else 0     # only to keep the dots apart
left.scatter(x, y + jitter, s=14, color="C0", alpha=0.8, label="data")
for k in range(1, min(4, len(path) - 1)):
    left.plot(g, inverse_link(G @ path[k]), color="C1", lw=1, alpha=0.25 + 0.15 * k)
left.plot([], [], color="C1", lw=1, alpha=0.5, label="after the first IRLS steps")
left.plot(g, inverse_link(G @ beta), color="C1", lw=3, label="GLM fit")
left.plot(g, inverse_link(G @ [TRUE_B0, TRUE_B1]), ":", color="C2", lw=2, label="true mean")
left.plot(g, G @ ols, "--", color="0.5", lw=1.8, label="ordinary least-squares line")
low, high = min(0, y.min()), max(y.max(), inverse_link(G[:-6] @ beta).max())
left.set(title=f"{FAMILY} data", xlabel="x", ylabel="y", xlim=(-2.2, 4.2),
         ylim=(low - 0.08 * (high - low) - 0.1, 1.1 * high + 0.2))
left.axhline(0, color="0.7", lw=1)
left.legend(loc="best")

deviances = np.array([deviance(b) for b in path])
right.semilogy(np.maximum(deviances - deviances.min(), 1e-12), "o-", color="C1")
right.set(title="how far the deviance is above its minimum", xlabel="IRLS step (0 = all coefficients zero)")

print("step   β₀       β₁       deviance")
for k, (b, d) in enumerate(zip(path[:8], deviances)):
    print(f"{k:<7}{b[0]:<9.3f}{b[1]:<9.3f}{d:.2f}")
print(f"final  {beta[0]:<9.3f}{beta[1]:<9.3f}{deviances[-1]:.2f}   (true β: {TRUE_B0}, {TRUE_B1})")
if FAMILY != "gaussian":
    what = "expected count" if FAMILY == "poisson" else "odds"
    print(f"one more unit of x multiplies the {what} by {np.exp(beta[1]):.3f}")
print(f"OLS line at x = −2 predicts {ols @ [1, -2]:.2f}, the GLM {inverse_link(beta @ [1, -2]):.2f}")
plt.show()
