"""Propensity scores & matching.

Fits a propensity score by logistic regression, pairs every treated person with
the closest untreated one, and checks balance and the estimated effect.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MATCH_ON = "propensity"  # "propensity", "mahalanobis" (both covariates), "age" or "none"
CONFOUNDING = 1.0        # how strongly age and severity drive treatment
CALIPER = 0.2            # largest allowed distance in SDs; np.inf = no limit
K = 1                    # controls per treated person
REPLACEMENT = True       # may a control be used more than once?
N = 260
SEED = 4


def simulate(rng):
    """Older, sicker people are treated more often and also have higher outcomes."""
    age = rng.normal(size=N)
    severity = 0.3 * age + np.sqrt(1 - 0.3**2) * rng.normal(size=N)
    p = 1 / (1 + np.exp(0.9 - CONFOUNDING * (0.9 * age + 0.8 * severity)))
    treated = rng.random(N) < p
    effect = 1 + 0.4 * age
    y = effect * treated + 1.2 * age + 1.2 * severity + rng.normal(0, 0.7, N)
    return np.c_[age, severity], treated, effect, y


def fit_logistic(X, t, steps=25):
    """Newton's method; returns the fitted log-odds of treatment for everybody."""
    A = np.c_[np.ones(len(X)), X]
    beta = np.zeros(A.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ beta))
        beta += np.linalg.solve((A.T * (p * (1 - p))) @ A, A.T @ (t - p))
    return A @ beta


def distances(X, logit):
    """Distance between every pair of people, in standard deviations."""
    if MATCH_ON == "propensity":
        return abs(logit[:, None] - logit) / logit.std()
    if MATCH_ON == "age":
        return abs(X[:, None, 0] - X[:, 0])
    inverse = np.linalg.inv([[1, 0.3], [0.3, 1]])
    d = X[:, None] - X
    return np.sqrt(np.einsum("ijk,kl,ijl->ij", d, inverse, d))


def match(dist, treated, logit):
    """Greedy nearest neighbours, hardest cases (highest scores) first."""
    pairs, free = {}, ~treated
    for i in sorted(np.flatnonzero(treated), key=lambda i: -logit[i]):
        candidates = np.flatnonzero(free & (dist[i] <= CALIPER))
        if len(candidates):
            pairs[i] = candidates[np.argsort(dist[i, candidates])[:K]]
            if not REPLACEMENT:
                free[pairs[i]] = False
    return pairs


# --- compute ------------------------------------------------------------
X, treated, effect, y = simulate(np.random.default_rng(SEED))
logit = fit_logistic(X, treated)
score = 1 / (1 + np.exp(-logit))
pairs = {} if MATCH_ON == "none" else match(distances(X, logit), treated, logit)


def gap(v):
    """Average (treated - their matched controls) of any quantity v."""
    return np.mean([v[i] - v[js].mean() for i, js in pairs.items()]) if pairs else np.nan


traits = {"age": X[:, 0], "severity": X[:, 1], "age × severity": X[:, 0] * X[:, 1],
          "propensity (logit)": logit}
balance = {}
for name, v in traits.items():  # standardized mean difference before and after
    sd = np.sqrt((v[treated].var(ddof=1) + v[~treated].var(ddof=1)) / 2)
    balance[name] = (v[treated].mean() - v[~treated].mean()) / sd, gap(v) / sd

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["who", "score"], ["who", "balance"]], figsize=(10, 5.6),
                             width_ratios=[1.2, 1], layout="constrained")
for i, js in pairs.items():
    for j in js:
        ax["who"].plot(*X[[i, j]].T, color="0.6", lw=0.8, zorder=1)
used = np.zeros(N, bool)
used[list(pairs) + [j for js in pairs.values() for j in js]] = True
for group, color, name in [(treated, "C1", "treated"), (~treated, "C0", "untreated")]:
    ax["who"].scatter(*X[group & used].T, s=24, color=color, label=f"{name}, matched", zorder=2)
    ax["who"].scatter(*X[group & ~used].T, s=18, facecolor="none", edgecolor=color, alpha=0.6,
                      label=f"{name}, unmatched")
ax["who"].set(title=f"matching on {MATCH_ON}", xlabel="age (standardized)", ylabel="severity")
ax["who"].legend(loc="lower right")

bins = np.linspace(0, 1, 21)
for group, color, sign, name in [(treated, "C1", 1, "treated"), (~treated, "C0", -1, "untreated")]:
    for mask, alpha, label in [(group, 0.35, name), (group & used, 1, f"{name}, matched")]:
        counts = np.histogram(score[mask], bins)[0]
        ax["score"].bar(bins[:-1] + 0.025, sign * counts, 0.046, color=color, alpha=alpha, label=label)
ax["score"].set(title="overlap of the scores", xlabel="estimated propensity score", ylabel="people")
ax["score"].legend(loc="lower right")

rows = np.arange(len(balance))[::-1]
before, after = np.array(list(balance.values())).T
ax["balance"].axvspan(-0.1, 0.1, color="C2", alpha=0.2, label="target")
ax["balance"].hlines(rows, after, before, color="0.6", lw=1)
ax["balance"].scatter(before, rows, facecolor="white", edgecolor="C7", zorder=3, label="before")
ax["balance"].scatter(after, rows, color="C2", zorder=3, label="after")
ax["balance"].set(title="balance", xlabel="standardized mean difference", yticks=rows,
                  yticklabels=list(balance), ylim=(-0.5, 4.1))
ax["balance"].legend(loc="upper right", ncols=3)

print(f"true effect on the treated   {effect[treated].mean():.2f}")
print(f"naive difference             {y[treated].mean() - y[~treated].mean():.2f}")
if pairs:
    print(f"matched estimate             {gap(y):.2f}")
    print(f"true effect on the matched   {effect[list(pairs)].mean():.2f}")
    print(f"treated people matched       {len(pairs)} of {treated.sum()}")
    print(f"distinct controls used       {(used & ~treated).sum()}")
for name, (b, a) in balance.items():
    print(f"SMD {name:<25}{b:5.2f} -> {a:5.2f}")
plt.show()
