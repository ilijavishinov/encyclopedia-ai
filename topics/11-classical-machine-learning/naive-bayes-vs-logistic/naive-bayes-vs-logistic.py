"""Gaussian naive Bayes vs logistic regression.

Fits both linear classifiers on growing data sets, computes their exact error on new
data and finds where the learning curves cross.
"""
import matplotlib.pyplot as plt
import numpy as np
from math import erf

# --- knobs (same as on the page) ---------------------------------------
DEPENDENCE = "noise partner"  # "noise partner" or "near copies"
RHO = 0.3                     # correlation inside each pair of features
FEATURES = 20                 # even number
PENALTY = 0.01                # lambda of logistic regression
N_SHOWN = 40                  # training size of the lower pictures, one of SIZES
SIZES = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]
REPETITIONS = 30
SEPARATION = 2.0
SEED = 10

# --- two Gaussian classes; features come in correlated pairs -----------------
d = FEATURES
partner = DEPENDENCE == "noise partner"
delta = np.full(d, SEPARATION / np.sqrt(d / 2 if partner else d))      # difference of the class means
if partner:
    delta[1::2] = 0                                                    # says nothing about the class
cov = np.kron(np.eye(d // 2), [[1, RHO], [RHO, 1]])
root = np.linalg.cholesky(cov)


def sample(n, rng):
    y = rng.choice([-1, 1], n)
    y[:4] = [-1, 1, -1, 1]
    return y[:, None] * delta / 2 + rng.normal(size=(n, d)) @ root.T, y


def naive_bayes(X, y):
    """Weights from class means and variances, one feature at a time. Nothing is optimised."""
    A, B = X[y == -1], X[y == 1]
    m0, m1 = A.mean(axis=0), B.mean(axis=0)
    variance = (((A - m0) ** 2).sum(axis=0) + ((B - m1) ** 2).sum(axis=0)) / (len(y) - 2)
    return np.r_[(m1 - m0) / variance, np.log(len(B) / len(A)) - ((m1**2 - m0**2) / (2 * variance)).sum()]


def logistic_regression(X, y):
    """All weights together, by Newton's method with step halving."""
    Z = np.column_stack([X, np.ones(len(X))]) * y[:, None]
    ridge = np.r_[np.full(d, PENALTY), 1e-8]

    def cost(w):
        return np.logaddexp(0, -Z @ w).sum() + (ridge * w**2).sum() / 2

    w = np.zeros(d + 1)
    for _ in range(60):
        q = 1 / (1 + np.exp(np.clip(Z @ w, -35, 35)))
        step = np.linalg.solve(Z.T @ (Z * (q * (1 - q))[:, None]) + np.diag(ridge), Z.T @ q - ridge * w)
        size = 1.0
        while cost(w + size * step) > cost(w) and size > 1e-4:
            size /= 2
        w = w + size * step
        if abs(size * step).max() < 1e-4:
            break
    return w


def normal_cdf(z):
    return (1 + erf(z / np.sqrt(2))) / 2


def score_distribution(w):
    """The score w.x + b of a new example is normal: mean b +- half, with this spread."""
    return w[:d] @ delta / 2, np.sqrt(w[:d] @ cov @ w[:d]), w[d]


def exact_error(w):
    half, spread, b = score_distribution(w)
    return (normal_cdf((-half - b) / spread) + normal_cdf((-half + b) / spread)) / 2


def confidence(w):
    """Average probability the model gives to its own answer."""
    half, spread, b = score_distribution(w)
    u = np.linspace(-4, 4, 161)
    density = np.exp(-u**2 / 2) / np.exp(-u**2 / 2).sum()
    scores = np.abs([half + b + spread * u, -half + b + spread * u])
    return (density / (1 + np.exp(-scores))).sum() / 2


errors = np.zeros((2, len(SIZES)))
for r in range(REPETITIONS):
    X, y = sample(SIZES[-1], np.random.default_rng([SEED, r]))
    for i, n in enumerate(SIZES):
        rules = naive_bayes(X[:n], y[:n]), logistic_regression(X[:n], y[:n])
        errors[:, i] += [exact_error(w) / REPETITIONS for w in rules]
        if r == 0 and n == N_SHOWN:
            X_shown, y_shown, shown = X[:n], y[:n], rules
best = np.r_[np.linalg.solve(cov, delta), 0]
final = exact_error(np.r_[delta, 0]), exact_error(best)
gap = errors[0] - errors[1]                        # negative: naive Bayes is ahead
crossing = None
for i in range(1, len(SIZES)):
    if gap[i - 1] < 0 <= gap[i]:
        crossing = SIZES[i - 1] * (SIZES[i] / SIZES[i - 1]) ** (gap[i - 1] / (gap[i - 1] - gap[i]))

# --- draw ---------------------------------------------------------------
names, colors = ["naive Bayes", "logistic regression"], ["C0", "C1"]
fig, ax = plt.subplot_mosaic([["curves", "curves"], ["plane", "weights"]], figsize=(9, 7.6), layout="constrained")
for k in (0, 1):
    ax["curves"].semilogx(SIZES, errors[k], "o-", color=colors[k], label=names[k])
    ax["curves"].axhline(final[k], color=colors[k], ls="--", lw=1)
if crossing:
    ax["curves"].axvline(crossing, color="C3", label=f"crossing at n ≈ {crossing:.0f}")
ax["curves"].set(title="error on new data (dashed: with endless data)", xlabel="training examples n", ylim=(0, None))
ax["curves"].legend()
for k, color in [(-1, "C2"), (1, "C6")]:
    ax["plane"].scatter(*X_shown[y_shown == k][:200, :2].T, s=16, color=color, alpha=0.8, label=f"class {(k + 1) // 2}")
line = np.array([-9, 9])
for w, color, style in [(best, "k", "--"), (shown[0], "C0", "-"), (shown[1], "C1", "-")]:
    normal = w[:2] / np.linalg.norm(w[:2])
    foot = -w[d] / np.linalg.norm(w[:2]) * normal
    ax["plane"].plot(foot[0] - line * normal[1], foot[1] + line * normal[0], color=color, ls=style)
ax["plane"].set(title=f"first two features, n = {N_SHOWN}", xlabel="feature 1", ylabel="feature 2")
ax["plane"].set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6))
ax["plane"].legend(loc="upper left")
j = np.arange(1, min(d, 20) + 1)
for w, kind in [(best, None), (shown[0], 0), (shown[1], 1)]:
    unit = w[:len(j)] / np.linalg.norm(w[:d])
    if kind is None:
        ax["weights"].bar(j, unit, color="0.8", label="best possible")
    else:
        ax["weights"].plot(j + 0.3 * kind - 0.15, unit, "o", ms=5, color=colors[kind], label=names[kind])
ax["weights"].set(title="weights, scaled to length 1", xlabel="feature")
ax["weights"].legend(fontsize=8)

print(f"{'n':>6}{names[0]:>14}{names[1]:>22}")
for i, n in enumerate(SIZES):
    print(f"{n:>6}{errors[0, i]:>14.1%}{errors[1, i]:>22.1%}")
print(f"{'final':>6}{final[0]:>14.1%}{final[1]:>22.1%}")
print("crossing:", f"n = {crossing:.0f}" if crossing else "none")
for name, w in zip(names, shown):
    print(f"{name} at n = {N_SHOWN}: {confidence(w):.0%} sure, {1 - exact_error(w):.0%} right")
plt.show()
