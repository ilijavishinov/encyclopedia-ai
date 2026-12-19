"""Nested and time-series cross-validation.

Part 1: choosing the best of many models by CV score and reporting that same score is too optimistic;
nested CV is not. Part 2: on a time series, random folds put the neighbours of every validation point
in the training set and report far too small an error.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
N = 60                 # sample size (part 1)
SIGNAL = 0.0           # signal in feature 1; 0 = every feature is noise
AUTOCORRELATION = 0.95 # of the time series (part 2)
SPLIT = "random"       # split shown in the figure: random, blocked, forward
FOLD = 1               # fold shown
SEED = 9
REPEATS = 30           # simulated datasets
K = 5                  # folds
TRIED = [1, 2, 5, 10, 20, 50, 100, 200]         # number of configurations to choose from
SERIES = 60            # simulated time series
T, HORIZON, NEIGHBOURS, GAP = 240, 20, 5, 5
rng = np.random.default_rng(SEED)


# --- part 1: configuration j = a one-feature nearest-centroid classifier on feature j ----
def fit(X, y):
    """Threshold halfway between the class means, for all features at once."""
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    return (m0 + m1) / 2, np.where(m1 >= m0, 1, -1)


def hits(model, X, y):
    threshold, side = model
    return (side * (X - threshold) > 0) == (y[:, None] == 1)


def cv_accuracy(X, y, fold):
    """Cross-validated accuracy of every configuration."""
    return np.concatenate([hits(fit(X[fold != k], y[fold != k]), X[fold == k], y[fold == k]) for k in range(K)]).mean(0)


def true_accuracy(model):
    """Exact accuracy on new data: class means are ±SIGNAL/2 for feature 1 and 0 for the others."""
    threshold, side = model
    mean = np.where(np.arange(len(threshold)) == 0, SIGNAL / 2, 0)
    accuracy = (norm.sf(threshold - mean) + norm.cdf(threshold + mean)) / 2
    return np.where(side > 0, accuracy, 1 - accuracy)


def one_dataset():
    """Reported (best CV score), nested and true accuracy for every number of configurations."""
    y = np.arange(N) % 2
    X = rng.normal(size=(N, TRIED[-1]))
    X[:, 0] += SIGNAL * (y - 0.5)
    outer, inner = rng.permutation(N) % K, rng.permutation(N) % K
    score, real = cv_accuracy(X, y, outer), true_accuracy(fit(X, y))
    nested = np.zeros(len(TRIED))
    for k in range(K):                                  # the search is repeated without outer fold k ...
        train = outer != k
        inner_score = cv_accuracy(X[train], y[train], inner[train])
        correct = hits(fit(X[train], y[train]), X[~train], y[~train])
        nested += [correct[:, inner_score[:m].argmax()].sum() / N for m in TRIED]   # ... which then grades it
    return [score[:m].max() for m in TRIED], nested, [real[score[:m].argmax()] for m in TRIED]


# --- part 2: predict y[t] by the mean of the 5 training points nearest in time -----------
def predict(y, train, times):
    distance = abs(times[:, None] - train)
    return y[train[np.argsort(distance, axis=1, kind="stable")[:, :NEIGHBOURS]]].mean(1)


def splits(scheme):
    """List of (training times, validation times)."""
    t = np.arange(T)
    if scheme == "random":
        fold = rng.permutation(T) % 5
        return [(t[fold != k], t[fold == k]) for k in range(5)]
    if scheme == "blocked":     # whole blocks, with a gap on both sides
        blocks = np.split(t, 10)
        return [(t[(t < b[0] - GAP) | (t > b[-1] + GAP)], b) for b in blocks]
    return [(t[:origin], t[origin:origin + HORIZON]) for origin in range(140, T, HORIZON)]   # forward chaining


def simulate_series():
    level, y = rng.normal(), []
    for _ in range(T + HORIZON):
        level = AUTOCORRELATION * level + np.sqrt(1 - AUTOCORRELATION**2) * rng.normal()
        y.append(level + 0.4 * rng.normal())
    return np.array(y)


# --- compute ------------------------------------------------------------
results = np.array([one_dataset() for _ in range(REPEATS)])     # (datasets, 3 estimates, len(TRIED))
all_series = [simulate_series() for _ in range(SERIES)]
future = (np.arange(T), np.arange(T, T + HORIZON))
mse = {}
for scheme in ["random", "blocked", "forward", "future"]:
    errors = [np.concatenate([(y[val] - predict(y, train, val)) ** 2
                              for train, val in ([future] if scheme == "future" else splits(scheme))]) for y in all_series]
    mse[scheme] = np.mean(errors)

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.5, 10), height_ratios=[1.3, 1, 0.8], layout="constrained")
for i, (name, style) in enumerate([("non-nested: best CV score (what gets reported)", "C7-"), ("nested CV estimate", "C0-"),
                                   ("true accuracy of the selected model", "k--")]):
    a.plot(TRIED, results[:, i].mean(0), style, lw=2.4, label=name)
    if i < 2:
        a.fill_between(TRIED, *np.quantile(results[:, i], [0.25, 0.75], axis=0), color=style[:2], alpha=0.15)
a.set(title=f"selection bias: n = {N}, signal {SIGNAL}", xscale="log", xlabel="configurations tried",
      ylabel="accuracy", ylim=(0.35, 1))
a.set_xticks(TRIED, TRIED)
a.minorticks_off()
a.legend(loc="upper left")

y, (train, val) = all_series[0], splits(SPLIT)[FOLD - 1]
b.axvspan(T, T + HORIZON, color="0.9", label="future")
b.plot(y, color="0.8", lw=1)
b.plot(train, y[train], ".", color="C0", label="training")
b.plot(val, y[val], ".", color="C1", ms=8, label="validation")
b.plot(val, predict(y, train, val), ".", color="k", ms=4, label="prediction")
b.set(title=f"{SPLIT} split, fold {FOLD}", xlabel="time t", ylabel="y",
      xlim=(-2, T + HORIZON), ylim=(y.min() - 0.3, y.max() + 1.3))
b.legend(loc="upper left", ncols=4)

bars = c.bar(["random 5-fold", "blocked + gap", "forward chaining", "true future error"], mse.values(), 0.65,
             color=["C7", "C3", "C0", "0.6"])
c.bar_label(bars, fmt="%.2f", label_type="center", color="white", weight="bold")
c.axhline(mse["future"], color="k", ls="--", lw=1)
c.set(title=f"reported error, autocorrelation {AUTOCORRELATION} ({SERIES} series)", ylabel="mean squared error",
      ylim=(0, 1.2 * max(mse.values())))

print("configurations tried     " + "".join(f"{m:>7}" for m in TRIED))
for name, row in zip(["non-nested (best score)", "nested CV", "true accuracy"], results.mean(0)):
    print(f"{name:<25}" + "".join(f"{v:>7.3f}" for v in row))
print("\ntime series, mean squared error")
for name, value in mse.items():
    print(f"{name:<9}{value:.3f}")
plt.show()
