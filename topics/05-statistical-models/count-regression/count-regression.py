"""Count models: negative binomial & zero-inflated regression.

Simulates counts that are wilder than Poisson, fits three count regressions from
scratch, and compares what each one says about the spread and the zeros.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "NB"       # NB (hidden rates differ), ZIP (some cases always zero), Poisson (pure luck)
SHOWN = "Poisson"  # model drawn in the top plot: Poisson, NB, ZIP
ALPHA = 1.0        # true dispersion of the hidden rates (NB)
PI = 0.4           # true share of always-zero cases (ZIP)
BETA1 = 0.5        # true effect of x on the log of the mean
N = 200
SEED = 3
BETA0 = 0.6


def simulate(rng):
    x = rng.uniform(0, 4, N)
    rate = np.exp(BETA0 + BETA1 * x)
    if TRUTH == "NB":                                  # every case has its own hidden multiplier
        rate = rate * rng.gamma(1 / ALPHA, ALPHA, N)
    if TRUTH == "ZIP":                                 # some cases are not in the game at all
        rate = rate * (rng.random(N) >= PI)
    return x, rng.poisson(rate)


def irls(X, y, alpha=0.0, weights=1.0):
    """Log-link regression with Var(y) = mu + alpha * mu^2, by reweighted least squares."""
    beta = np.array([np.log(y.mean() + 0.1), 0.0])
    for _ in range(50):
        mu = np.exp(X @ beta)
        w = weights * mu / (1 + alpha * mu)
        information = X.T @ (w[:, None] * X)
        change = np.linalg.solve(information, X.T @ (w * (y - mu) / mu))
        beta = beta + np.clip(change, -2, 2)
        if abs(change).max() < 1e-10:
            break
    return beta, np.sqrt(np.linalg.inv(information)[1, 1])


def log_poisson(k, mu):
    return k * np.log(mu) - mu - gammaln(k + 1)


def log_negbin(k, mu, alpha):
    r = 1 / alpha
    return (gammaln(k + r) - gammaln(r) - gammaln(k + 1)
            + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu)))


def fit_negbin(X, y):
    """Alternate between the coefficients and the dispersion alpha."""
    log_alpha = 0.0
    for _ in range(20):
        beta, se = irls(X, y, np.exp(log_alpha))
        mu = np.exp(X @ beta)
        log_alpha = minimize_scalar(lambda a: -log_negbin(y, mu, np.exp(a)).sum(), bounds=(-7, 3),
                                    method="bounded").x
    return beta, se, np.exp(log_alpha)


def fit_zip(X, y):
    """EM: guess which zeros are structural, refit, repeat."""
    pi, beta = 0.3, irls(X, y)[0]
    for _ in range(300):
        accidental = (1 - pi) * np.exp(-np.exp(X @ beta))
        in_game = np.where(y == 0, accidental / (pi + accidental), 1.0)
        pi = 1 - in_game.mean()
        beta = irls(X, y, weights=in_game)[0]
    return beta, pi


# --- compute ------------------------------------------------------------
x, y = simulate(np.random.default_rng(SEED))
X = np.c_[np.ones(N), x]
(beta_p, se_p), (beta_nb, se_nb, alpha) = irls(X, y), fit_negbin(X, y)
beta_z, pi = fit_zip(X, y)
mu_p = np.exp(X @ beta_p)
phi = ((y - mu_p)**2 / mu_p).sum() / (N - 2)           # about 1 if the Poisson spread is right

k = np.arange(400)[:, None]                            # P(count = k): rows k, columns x
PMF = {
    "Poisson": lambda x: np.exp(log_poisson(k, np.exp(beta_p[0] + beta_p[1] * x))),
    "NB": lambda x: np.exp(log_negbin(k, np.exp(beta_nb[0] + beta_nb[1] * x), alpha)),
    "ZIP": lambda x: (1 - pi) * np.exp(log_poisson(k, np.exp(beta_z[0] + beta_z[1] * x))) + pi * (k == 0),
}
n_params = {"Poisson": 2, "NB": 3, "ZIP": 3}
colors = {"Poisson": "C3", "NB": "C6", "ZIP": "C2"}
aic = {m: 2 * n_params[m] - 2 * np.log(f(x)[y, np.arange(N)]).sum() for m, f in PMF.items()}


def spread(pmf):
    mean = (k * pmf).sum(0)
    return mean, (k**2 * pmf).sum(0) - mean**2


def central_range(pmf):
    cdf = pmf.cumsum(0)
    return (cdf >= 0.05).argmax(0), (cdf >= 0.95).argmax(0)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["var", "zeros"]], figsize=(9, 7), layout="constrained")
g = np.linspace(0, 4, 81)
low, high = central_range(PMF[SHOWN](g))
ax["data"].fill_between(g, low - 0.4, high + 0.4, color=colors[SHOWN], alpha=0.2,
                        label="range for at least 90% of cases")
ax["data"].scatter(x, y, s=12, alpha=0.7, label="observed counts")
ax["data"].plot(g, spread(PMF[SHOWN](g))[0], color=colors[SHOWN], lw=3, label=f"fitted mean ({SHOWN})")
ax["data"].plot(g, (1 - PI if TRUTH == "ZIP" else 1) * np.exp(BETA0 + BETA1 * g), "k--", label="true mean")
ax["data"].set(xlabel="x", ylabel="count y", ylim=(-0.6, max(8, 1.25 * np.quantile(y, 0.99))))
ax["data"].legend(loc="upper left")

bins = np.array_split(np.argsort(x), 8)                # 8 groups of cases with similar x
means, variances = [y[b].mean() for b in bins], [y[b].var(ddof=1) for b in bins]
for m, f in PMF.items():
    ax["var"].plot(*spread(f(np.linspace(-3, 4.3, 120))), color=colors[m], label=m)
ax["var"].plot(means, variances, "o", color="C0", label="data, 8 groups")
ax["var"].set(title="spread", xlabel="mean count", ylabel="variance", xlim=(0, 1.1 * max(means)),
              ylim=(0, 1.1 * max(variances)))
ax["var"].legend()

zeros = {"data": (y == 0).mean(), **{m: f(x)[0].mean() for m, f in PMF.items()}}
bars = ax["zeros"].bar(list(zeros), list(zeros.values()), color=["C0", *colors.values()])
ax["zeros"].bar_label(bars, fmt="{:.0%}")
ax["zeros"].set(title="share of zeros")

inside = {m: ((y >= lo) & (y <= hi)).mean() for m, f in PMF.items() for lo, hi in [central_range(f(x))]}
print(f"dispersion ratio      {phi:.2f}  (Poisson: about 1)")
print(f"SE of the effect      Poisson {se_p:.3f}, quasi-Poisson {se_p * phi**0.5:.3f}, NB {se_nb:.3f}")
print(f"estimated effect      Poisson {beta_p[1]:.2f}, NB {beta_nb[1]:.2f}, ZIP {beta_z[1]:.2f}, true {BETA1}")
print(f"alpha (NB), pi (ZIP)  {alpha:.2f}, {pi:.2f}")
for m in PMF:
    worse = aic[m] - min(aic.values())
    print(f"{m:<8} AIC above the best {worse:6.0f}   cases inside its range {inside[m]:.0%}")
plt.show()
