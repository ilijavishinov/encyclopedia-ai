"""Global forecasting models: one rule for all series, one per series, or something between?

Many short series follow similar but not equal AR(2) rules. The avoidable error of the next forecast is
computed exactly from each estimated rule, for series of different lengths.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LENGTH = 40           # length of each series in the left plot
N_SERIES = 50
DIFFERENCE = 0.10     # h: how much the true rules differ, 0 to 0.3
LAGS = 2              # past values used by the models, 2 to 8
SEED = 1

LENGTHS = sorted({15, 25, 40, 60, 100, 160, 250, 400, 630, 1000, LENGTH})
rng = np.random.default_rng(SEED)


def true_rule():
    """Weights of the last two values, scattered around (0.5, 0.2); redrawn until the series is stable."""
    while True:
        a, b = np.array([0.5, 0.2]) + DIFFERENCE * rng.normal(size=2)
        if a + b < 0.95 and b - a < 0.95 and b > -0.95:
            return a, b


def simulate(a, b, n, burn=100):
    noise, y = rng.normal(size=n + burn), np.zeros(n + burn)
    for t in range(2, n + burn):
        y[t] = a * y[t - 1] + b * y[t - 2] + noise[t]
    return y[burn:]


def covariance(a, b):
    """Exact covariance matrix of LAGS neighbouring values (noise variance 1)."""
    g = [(1 - b) / ((1 + b) * ((1 - b) ** 2 - a ** 2))]
    g.append(a / (1 - b) * g[0])
    while len(g) < LAGS:
        g.append(a * g[-1] + b * g[-2])
    return np.array([[g[abs(i - j)] for j in range(LAGS)] for i in range(LAGS)])


def examples(y):
    """Inputs: the last LAGS values. Target: the next one."""
    X = np.column_stack([y[LAGS - 1 - k:len(y) - 1 - k] for k in range(LAGS)])
    return X, y[LAGS:]


# --- compute ------------------------------------------------------------
rules = np.array([true_rule() for _ in range(N_SERIES)])
series = [simulate(a, b, max(LENGTHS)) for a, b in rules]
truth = np.pad(rules, ((0, 0), (0, LAGS - 2)))
covs = np.array([covariance(a, b) for a, b in rules])


def avoidable_error(estimate):
    d = estimate - truth
    return np.einsum("ni,nij,nj->n", d, covs, d)


errors, fits = {}, {}
for T in LENGTHS:
    data = [examples(y[:T]) for y in series]
    XX, Xy = np.array([X.T @ X for X, _ in data]), np.array([X.T @ t for X, t in data])
    common = np.linalg.solve(XX.sum(0), Xy.sum(0))              # global: all examples in one table
    # local: one table per series (the tiny 1e-6 keeps it solvable with fewer examples than weights)
    local = np.linalg.solve(XX + 1e-6 * np.eye(LAGS), Xy[..., None])[..., 0]
    pull = 1 / max(DIFFERENCE, 1e-3) ** 2                       # partial pooling: stay near the common rule
    partial = np.linalg.solve(XX + pull * np.eye(LAGS), (Xy + pull * common)[..., None])[..., 0]
    errors[T] = [avoidable_error(e) for e in (local, common, partial)]
    fits[T] = local, common

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
local, common = fits[LENGTH]
left.plot([rules[:, 0], local[:, 0]], [rules[:, 1], local[:, 1]], color="C0", lw=0.8, alpha=0.4)
left.scatter(local[:, 0], local[:, 1], s=18, color="C0", label="local estimate (line = its error)")
left.scatter(rules[:, 0], rules[:, 1], s=14, color="k", label="true rule of each series", zorder=3)
left.scatter(*common[:2], s=130, marker="x", lw=3, color="C1", label="global model", zorder=4)
left.set(title=f"{N_SERIES} series of length {LENGTH}", xlabel="weight of the last value",
         ylabel="weight of the value before")
left.legend()
names = ["local: one model per series", "global: one model for all", "partial pooling"]
for k, name in enumerate(names):
    right.loglog(LENGTHS, [errors[T][k].mean() for T in LENGTHS], "o-", ms=4, color=f"C{k}", label=name)
right.axvline(LENGTH, color="0.5", ls="--", lw=1)
right.set(title="who forecasts better?", xlabel="length of each series T", ylabel="avoidable error")
right.legend()

for k, name in enumerate(names):
    print(f"{name:28s} avoidable error {errors[LENGTH][k].mean():.4f}")
print(f"global beats local for {np.mean(errors[LENGTH][1] < errors[LENGTH][0]):.0%} of the series")
better = [T for T in LENGTHS if errors[T][0].mean() < errors[T][1].mean()]
print("local is better from length", better[0] if better else f"> {max(LENGTHS)}")
plt.show()
