"""Bayesian model averaging for linear regression.

Fits all 64 subsets of six predictors, turns their marginal likelihoods into weights and compares
the weighted average with the habit of keeping only the best model.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student

# --- knobs (same as on the page) ---------------------------------------
N = 30                # rows of data
TWIN_CORRELATION = 0.8    # correlation of x1 and x2
PRIOR_G = "n"         # "n", 5 (tight) or 10_000 (very vague)
INCLUSION = 0.5       # prior probability that a predictor is in the model
COEFFICIENT = 0       # predictor shown in the middle plot (0 = x1)
SEED = 3
DATASETS = 400        # simulated datasets for the comparison
NEW_ROWS = 10         # new rows predicted per dataset

TRUE = np.array([0.6, 0, 0.4, 0.2, 0, 0])
P = len(TRUE)
G = N if PRIOR_G == "n" else PRIOR_G
MODELS = [np.array(s, dtype=int) for k in range(P + 1) for s in combinations(range(P), k)]
FULL, TRUTH = len(MODELS) - 1, [tuple(m) for m in MODELS].index((0, 2, 3))
rng = np.random.default_rng(SEED)


def make_data(n):
    X = rng.normal(size=(n, P))
    X[:, 1] = TWIN_CORRELATION * X[:, 0] + np.sqrt(1 - TWIN_CORRELATION**2) * X[:, 1]
    return X, X @ TRUE + rng.normal(size=n)


def fit_all(X, y):
    """Weight, coefficient means and (scaled) covariance of every model under Zellner's g-prior."""
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    gram, xy, total = Xc.T @ Xc, Xc.T @ yc, yc @ yc
    log_weight, beta, covariance, s2 = [], np.zeros((len(MODELS), P)), np.zeros((len(MODELS), P, P)), []
    for i, m in enumerate(MODELS):
        inverse = np.linalg.inv(gram[np.ix_(m, m)])
        ols = inverse @ xy[m]
        r2 = ols @ xy[m] / total
        log_weight.append(0.5 * (N - 1 - len(m)) * np.log(1 + G) - 0.5 * (N - 1) * np.log(1 + G * (1 - r2))
                          + len(m) * np.log(INCLUSION) + (P - len(m)) * np.log(1 - INCLUSION))
        shrink = G / (1 + G)
        s2.append(total * (1 + G * (1 - r2)) / ((1 + G) * (N - 1)))
        beta[i, m] = shrink * ols
        covariance[i][np.ix_(m, m)] = shrink * s2[-1] * inverse
    weight = np.exp(log_weight - logsumexp(log_weight))
    return weight, beta, covariance, np.array(s2)


def coefficient_cdf(value, j, weight, beta, covariance):
    """P(beta_j <= value | data), averaged over models; models without x_j put all their mass on 0."""
    sd = np.sqrt(covariance[:, j, j])
    inside = student.cdf((value - beta[:, j]) / np.where(sd > 0, sd, 1), N - 1)
    return weight @ np.where(sd > 0, inside, value >= 0)


# --- one dataset ------------------------------------------------------------
X, y = make_data(N)
weight, beta, covariance, s2 = fit_all(X, y)
order = np.argsort(-weight)
used = np.array([np.isin(np.arange(P), m) for m in MODELS])
inclusion = weight @ used

# --- many datasets: how well does each strategy predict, and do its intervals hold? -------------
log_score, covered, best_is_true = np.zeros(4), np.zeros(4), 0
for _ in range(DATASETS):
    Xd, yd = make_data(N)
    w, b, c, s = fit_all(Xd, yd)
    Xn, yn = make_data(NEW_ROWS)
    u = Xn - Xd.mean(axis=0)
    spread = np.sqrt(s[:, None] * (1 + 1 / N) + np.einsum("ra,mab,rb->mr", u, c, u))
    density = student.pdf((yn - yd.mean() - b @ u.T) / spread, N - 1) / spread   # models x new rows
    picks = [w.argmax(), FULL, None, TRUTH]
    for k, m in enumerate(picks):
        one = np.eye(len(MODELS))[m] if m is not None else w            # all weight on one model, or BMA
        log_score[k] += np.log(one @ density).mean()
        has_x1 = used[m, 0] if m is not None else True
        covered[k] += has_x1 and 0.05 < coefficient_cdf(TRUE[0], 0, one, b, c) < 0.95
    best_is_true += w.argmax() == TRUTH
loss = (log_score[3] - log_score) / DATASETS

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8.5, 9), height_ratios=[1.2, 1.2, 0.8], layout="constrained")
edges = np.r_[0, weight[order].cumsum()]
for i, m in enumerate(order):
    for j in MODELS[m]:
        ax[0].add_patch(plt.Rectangle((edges[i], j - 0.45), weight[m], 0.9, ec="white", lw=0.6,
                                      fc="C0" if beta[m, j] > 0 else "C7"))
ax[0].set(title="every column is a model (blue: positive coefficient, red: negative)",
          xlabel="posterior probability", ylim=(P - 0.5, -0.5))
ax[0].set_yticks(range(P), [f"x{j + 1}: {inclusion[j]:.0%}" for j in range(P)])
ax[0].grid(False)

j, best = COEFFICIENT, order[0]
sd = np.sqrt(covariance[:, j, j])
has = np.flatnonzero(used[:, j])
centre, reach = weight[has] @ beta[has, j] / inclusion[j], 4 * sd[has].max()
grid = np.linspace(min(-0.15, centre - reach), max(0.15, centre + reach), 400)
curve = lambda m: student.pdf((grid - beta[m, j]) / sd[m], N - 1) / sd[m]
average = sum(weight[m] * curve(m) for m in has)
ax[1].fill_between(grid, average, alpha=0.3, label="average over all models")
ax[1].bar(0, 1 - inclusion[j], width=0.02 * np.ptp(grid), color="C0",
          label=f"P(exactly 0) = {1 - inclusion[j]:.0%}")
if used[best, j]:
    ax[1].plot(grid, curve(best), "C1--", label="best model alone")
ax[1].axvline(TRUE[j], color="k", ls=":", label="true value")
ax[1].set(title=f"posterior of the coefficient of x{j + 1}", yticks=[])
ax[1].legend()

names = ["best single model", "all predictors", "model averaging", "true model (unknowable)"]
bars = ax[2].barh(names, loss, color=["C1", "C3", "C0", "0.5"])
ax[2].bar_label(bars, [f"90% interval covers {c / DATASETS:.0%}" for c in covered], padding=4)
ax[2].set(title=f"predictive loss, average of {DATASETS} datasets", xlabel="nats per new row",
          xlim=(0, 1.4 * max(loss)))
ax[2].invert_yaxis()

name = lambda m: " + ".join(f"x{j + 1}" for j in MODELS[m]) or "no predictors"
print(f"best model          {name(best)}, probability {weight[best]:.0%}")
print(f"models for 90%      {np.searchsorted(edges[1:], 0.9) + 1} of {len(MODELS)}")
print("inclusion           " + ", ".join(f"x{j + 1} {p:.0%}" for j, p in enumerate(inclusion)))
print(f"best = true model   in {best_is_true / DATASETS:.0%} of datasets")
for n, l, c in zip(names, loss, covered):
    print(f"{n:<24} loss {l:.3f}, 90% interval for x1 covers {c / DATASETS:.0%}")
plt.show()
