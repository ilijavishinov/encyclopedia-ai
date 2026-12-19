"""Linear and quadratic discriminant analysis: one Gaussian per class, then Bayes' rule.

With one shared covariance the boundaries are straight lines (LDA). With a covariance per class they
curve (QDA). Regularised discriminant analysis (RDA) blends the two.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
SHAPES = "different"   # true covariances of the classes: same, different
POINTS = 40            # training points per class, 4 to 150
CLASSES = 3            # 2 or 3
LAMBDA = 0.0           # RDA blend: 0 = QDA, 1 = LDA
SEED = 3

MEANS = np.array([[-1.1, -0.6], [1.2, -0.4], [0.1, 1.3]])[:CLASSES]
COVARIANCES = {
    "same": [[[0.5, 0.25], [0.25, 0.5]]] * 3,
    "different": [[[1.4, 0.0], [0.0, 0.08]], [[0.25, -0.2], [-0.2, 0.45]], [[0.12, 0.0], [0.0, 0.9]]],
}[SHAPES]


def sample(n, rng):
    X = np.vstack([rng.multivariate_normal(m, S, n) for m, S in zip(MEANS, COVARIANCES)])
    return X, np.repeat(np.arange(CLASSES), n)


def estimate(X, y):
    """Prior, mean and covariance of each class, and the pooled covariance."""
    groups = [X[y == k] for k in range(CLASSES)]
    counts = np.array([len(g) for g in groups])
    means = np.array([g.mean(axis=0) for g in groups])
    covariances = np.array([np.cov(g.T) for g in groups]) + 1e-4 * np.eye(2)    # tiny extra: invertible
    pooled = np.tensordot((counts - 1) / (counts.sum() - CLASSES), covariances, axes=1)
    return counts / counts.sum(), means, covariances, pooled


def scores(X, priors, means, covariances):
    """log prior + log Gaussian density of every class, without the constant that all share."""
    out = []
    for prior, mean, S in zip(priors, means, covariances):
        d = X - mean
        distance2 = np.sum(d @ np.linalg.inv(S) * d, axis=1)       # squared Mahalanobis distance
        out.append(np.log(prior) - np.log(np.linalg.det(S)) / 2 - distance2 / 2)
    return np.array(out).T


def blend(lam):
    return (1 - lam) * covariances + lam * pooled


def accuracy(X, y, S):
    return np.mean(scores(X, priors, means, S).argmax(axis=1) == y)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X, y = sample(POINTS, rng)
X_test, y_test = sample(300, rng)
priors, means, covariances, pooled = estimate(X, y)
lambdas = np.linspace(0, 1, 41)
train = [accuracy(X, y, blend(lam)) for lam in lambdas]
test = [accuracy(X_test, y_test, blend(lam)) for lam in lambdas]
name = {0: "QDA", 1: "LDA"}.get(LAMBDA, f"RDA, λ = {LAMBDA:g}")
w = np.linalg.solve(pooled, means[1] - means[0])        # Fisher's direction for the first two classes

# --- draw ---------------------------------------------------------------
fig, (left, right, curve) = plt.subplots(1, 3, figsize=(12.5, 4.7), width_ratios=[1.2, 1.2, 1],
                                          layout="constrained")
gx, gy = np.linspace(-3.2, 3.2, 260), np.linspace(-2.6, 3.2, 240)
plane = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
circle = np.array([np.cos(t := np.linspace(0, 2 * np.pi, 100)), np.sin(t)])
colors = ListedColormap([f"C{k}" for k in range(CLASSES)])
for ax, title, S in [(left, "LDA: one shared shape, straight boundaries", blend(1)),
                     (right, name, blend(LAMBDA))]:
    region = scores(plane, priors, means, S).argmax(axis=1).reshape(240, 260)
    ax.imshow(region, origin="lower", extent=(-3.2, 3.2, -2.6, 3.2), cmap=colors, vmin=0, vmax=CLASSES - 1,
              alpha=0.22)
    for k in range(CLASSES):
        ax.scatter(*X[y == k].T, s=13, color=f"C{k}", label=f"class {k + 1}")
        ellipse = means[k][:, None] + 2 * np.linalg.cholesky(S[k]) @ circle       # 2 standard deviations
        ax.plot(*ellipse, color=f"C{k}", lw=2)
        ax.plot(*means[k], "x", color="k", mew=2)
    ax.grid(False)
    ax.set(title=f"{title}\n{accuracy(X_test, y_test, S):.1%} of new points correct", xlim=(-3.2, 3.2),
           ylim=(-2.6, 3.2))
left.legend(loc="upper left", frameon=True, framealpha=0.8, edgecolor="none")
curve.plot(lambdas, train, label=f"training points ({POINTS} per class)")
curve.plot(lambdas, test, label="new points")
curve.axvline(LAMBDA, color="0.6", ls=":")
curve.set(title="blending the two", xlabel="λ     (0 = QDA, 1 = LDA)", ylabel="accuracy")
curve.legend()

for label, S in [("LDA", blend(1)), (name, blend(LAMBDA))]:
    print(f"{label:<14} accuracy {accuracy(X, y, S):.1%} training, {accuracy(X_test, y_test, S):.1%} test")
print(f"best λ for new points   {lambdas[np.argmax(test)]:.2f} ({max(test):.1%})")
print(f"covariance numbers      LDA 3, QDA {3 * CLASSES}")
print(f"Fisher direction, classes 1 and 2   {(w / np.linalg.norm(w)).round(2)}")
plt.show()
