"""Balanced accuracy & G-mean: every class counts the same.

Trains a logistic regression on imbalanced data and moves the decision threshold. Accuracy is best
where most positives are missed; balanced accuracy is best near the share of positives.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NEGATIVES_PER_POSITIVE = 20   # 1 to 50
THRESHOLD = 0.5               # flag a case when its probability is at least this
CLASS_WEIGHTS = False         # True: train with balanced class weights
SEED = 6
N_NEGATIVE = 800              # training negatives; the test set is 5 times larger

rng = np.random.default_rng(SEED)


def make_data(size=1):
    n_pos = max(8, round(N_NEGATIVE / NEGATIVES_PER_POSITIVE)) * size
    y = np.r_[np.zeros(N_NEGATIVE * size), np.ones(n_pos)]
    centre = np.where(y[:, None] == 1, [0.4, 0.28], [-0.35, -0.12])
    return centre + rng.normal(0, 0.42, (len(y), 2)), y


def probability(w, X):
    return 1 / (1 + np.exp(-(X @ w[:2] + w[2])))


def fit_logistic(X, y):
    """Newton's method on the (optionally class-weighted) log loss."""
    weight = np.ones(len(y))
    if CLASS_WEIGHTS:         # both classes get the same total weight
        weight = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    A, w, ridge = np.c_[X, np.ones(len(X))], np.zeros(3), 1e-3
    for _ in range(25):
        p = probability(w, X)
        gradient = A.T @ (weight * (p - y)) + ridge * w * [1, 1, 0]
        hessian = (A * (weight * p * (1 - p))[:, None]).T @ A + ridge * np.eye(3)
        w = w - np.linalg.solve(hessian, gradient)
    return w


def scores(p, y, threshold):
    flagged, positive = p >= threshold, y == 1
    tpr, tnr = flagged[positive].mean(), (~flagged[~positive]).mean()
    return {"accuracy": np.mean(flagged == positive),
            "balanced accuracy": (tpr + tnr) / 2,
            "G-mean": np.sqrt(tpr * tnr),
            "F1": 2 * (flagged & positive).sum() / (flagged.sum() + positive.sum()),
            "recall +": tpr, "recall −": tnr}


# --- compute ------------------------------------------------------------
X, y = make_data()
X_test, y_test = make_data(size=5)
w = fit_logistic(X, y)
p_test = probability(w, X_test)
prevalence = y_test.mean()
thresholds = np.arange(1, 100) / 100
curves = [scores(p_test, y_test, t) for t in thresholds]
now = scores(p_test, y_test, THRESHOLD)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9), height_ratios=[1.2, 1], layout="constrained")
g = np.linspace(-1.9, 1.9, 300)
grid = np.stack(np.meshgrid(g, g), -1)
flagged = probability(w, grid.reshape(-1, 2)).reshape(300, 300) - THRESHOLD
top.contourf(g, g, flagged, levels=[0, 1], colors=["C1"], alpha=0.12)
top.contour(g, g, flagged, levels=[0], colors="k", linewidths=2)
top.plot(*X[y == 0].T, ".", ms=5, alpha=0.5, label=f"training negatives ({np.sum(y == 0)})")
top.plot(*X[y == 1].T, "o", ms=6, color="C1", mec="white", label=f"training positives ({np.sum(y == 1)})")
top.set(title=f"shaded: predicted positive at t = {THRESHOLD}", xlabel="x₁", ylabel="x₂", xlim=(-1.9, 1.9), ylim=(-1.5, 1.6))
top.legend(loc="upper left", frameon=True, edgecolor="none")

best = {}
for name, style in [("accuracy", "C3-"), ("balanced accuracy", "C0-"), ("G-mean", "C2-"), ("F1", "C4--")]:
    values = np.array([s[name] for s in curves])
    best[name] = values.argmax()
    bottom.plot(thresholds, values, style, lw=2.2, label=name)
    bottom.plot(thresholds[best[name]], values.max(), "o", color=style[:2])
bottom.axvline(prevalence, color="0.5", ls="--", label=f"share of positives π = {prevalence:.1%}")
bottom.axvline(THRESHOLD, color="k", lw=1.2, label="current threshold")
bottom.set(title="scores on the test set (dots = maximum)", xlabel="decision threshold t", ylabel="score",
           xlim=(0, 1), ylim=(0, 1.02))
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3)

training = "class-weighted" if CLASS_WEIGHTS else "plain"
print(f"1 positive per {NEGATIVES_PER_POSITIVE} negatives, {training} logistic regression, t = {THRESHOLD}")
for name, value in now.items():
    i = best.get(name)
    print(f"{name:<19}{value:.3f}" + (f"   best {curves[i][name]:.3f} at t = {thresholds[i]:.2f}" if i is not None else ""))
print(f"majority baseline  {1 - prevalence:.3f}  (accuracy of always answering 'negative')")
plt.show()
