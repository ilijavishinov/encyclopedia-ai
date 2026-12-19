"""Linear classifiers compared.

Fits the same straight line with four losses (perceptron, hinge, logistic, squared)
and shows how strongly each training point pulls on the line.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
SEPARATION = 1.6       # distance between the two class centres
EXTRA_GROUP = "right"  # none, right (correct labels), wrong (wrong labels)
EXTRA_DISTANCE = 5.0
PENALTY = 0.01         # lambda
SHOW = "least squares"  # whose training points appear in the lower plots
SEED = 3
SD = 0.5

LOSSES = {             # name: (loss of the margin m, pull = minus its slope, colour)
    "perceptron": (lambda m: np.maximum(0, -m), lambda m: (m < 0) * 1.0, "C3"),
    "linear SVM": (lambda m: np.maximum(0, 1 - m), lambda m: (m < 1) * 1.0, "C6"),
    "logistic regression": (lambda m: np.logaddexp(0, -m), lambda m: 1 / (1 + np.exp(m)), "C2"),
    "least squares": (lambda m: (1 - m) ** 2, lambda m: 2 * (1 - m), "C7"),
}

rng = np.random.default_rng(SEED)
direction = np.array([np.cos(0.35), np.sin(0.35)])   # the ideal line is perpendicular to this
y = np.tile([-1, 1], 60)
X = y[:, None] * direction * SEPARATION / 2 + rng.normal(0, SD, (120, 2))
if EXTRA_GROUP != "none":
    centre = direction * SEPARATION / 2 + EXTRA_DISTANCE * np.array([np.cos(-0.75), np.sin(-0.75)])
    X = np.vstack([X, centre + rng.normal(0, 0.25, (15, 2))])
    y = np.r_[y, np.full(15, 1 if EXTRA_GROUP == "right" else -1)]
n = len(y)
Z = np.c_[X, np.ones(n)]                              # last column: the offset b
no_offset = np.diag([1.0, 1.0, 0.0])                  # the penalty does not touch the offset


def fit_logistic(steps=30):
    """Newton's method."""
    w = np.zeros(3)
    for _ in range(steps):
        pull = 1 / (1 + np.exp(y * (Z @ w)))
        grad = -Z.T @ (y * pull) / n + PENALTY * no_offset @ w
        hess = Z.T @ (Z * (pull * (1 - pull))[:, None]) / n + PENALTY * no_offset + 1e-9 * np.eye(3)
        w = w - np.linalg.solve(hess, grad)
    return w


def fit_least_squares():
    return np.linalg.solve(Z.T @ Z / n + PENALTY / 2 * no_offset + 1e-12 * np.eye(3), Z.T @ y / n)


def fit_svm(sweeps=1000):
    """Dual coordinate ascent; the offset is the weight of a constant feature 10 (almost unpenalised)."""
    F, cap = np.c_[X, np.full(n, 10.0)], 1 / (PENALTY * n)
    a, w, size = np.zeros(n), np.zeros(3), (F**2).sum(1)
    for _ in range(sweeps):
        before = a.copy()
        for i in rng.permutation(n):
            new = np.clip(a[i] - (y[i] * (w @ F[i]) - 1) / size[i], 0, cap)
            w += (new - a[i]) * y[i] * F[i]
            a[i] = new
        if abs(a - before).max() < 1e-4 * cap:
            break
    return w * [1, 1, 10]


def fit_perceptron(passes=20):
    w = np.zeros(3)
    for _ in range(passes):
        for i in rng.permutation(n):
            if y[i] * (w @ Z[i]) <= 0:
                w += y[i] * Z[i]
    return w


def accuracy(w):
    """Exact accuracy on fresh data from the two clouds."""
    shift, width = SEPARATION / 2 * (w[:2] @ direction), SD * np.linalg.norm(w[:2])
    return (norm.cdf((shift + w[2]) / width) + norm.cdf((shift - w[2]) / width)) / 2


def tilt(w):
    return np.degrees(np.arccos(w[:2] @ direction / np.linalg.norm(w[:2])))


fits = {"perceptron": fit_perceptron(), "linear SVM": fit_svm(),
        "logistic regression": fit_logistic(), "least squares": fit_least_squares()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "plane"], ["loss", "pull"]], figsize=(9, 7.5),
                             height_ratios=[1.5, 1], layout="constrained")
for label, color in [(-1, "C0"), (1, "C1")]:
    ax["plane"].scatter(*X[y == label].T, s=22, color=color, edgecolor="white", lw=0.5, label=f"class {label:+d}")
margin = y * (Z @ fits[SHOW])
m = np.linspace(-3, 4.5, 400)
for name, (loss, pull, color) in LOSSES.items():
    w, wide = fits[name], 3.5 if name == SHOW else 1.8
    foot = -w[2] * w[:2] / (w[:2] @ w[:2])            # the point of the line closest to the origin
    ax["plane"].axline(foot, foot + [-w[1], w[0]], color=color, lw=wide, label=name)
    ax["loss"].plot(m, loss(m), color=color, lw=wide)
    ax["pull"].plot(m, pull(m), color=color, lw=wide)
for key, f in (("loss", LOSSES[SHOW][0]), ("pull", LOSSES[SHOW][1])):
    for label, color in [(-1, "C0"), (1, "C1")]:
        ax[key].scatter(margin[y == label], f(margin[y == label]), s=14, color=color, edgecolor="white", lw=0.4, zorder=3)
    ax[key].axvline(0, color="k", ls=":", lw=1)
ax["plane"].set(xlim=(-3, 6.5), ylim=(-4.2, 2), aspect="equal", title="one data set, four lines")
ax["plane"].legend(loc="upper right")
ax["loss"].set(title=f"loss (dots: points under {SHOW})", xlabel="margin m", xlim=(-3, 4.5), ylim=(-0.1, 4))
ax["pull"].set(title="pull of each point = −slope of the loss", xlabel="margin m", xlim=(-3, 4.5), ylim=(-4, 4))

print(f"{'best possible':<22}{norm.cdf(SEPARATION / 2 / SD):.1%}")
for name, w in fits.items():
    print(f"{name:<22}{accuracy(w):.1%}   {tilt(w):.0f}° from the ideal direction")
orders = [accuracy(fit_perceptron()) for _ in range(12)]
print(f"perceptron, 12 orders {min(orders):.1%} to {max(orders):.1%}")
plt.show()
