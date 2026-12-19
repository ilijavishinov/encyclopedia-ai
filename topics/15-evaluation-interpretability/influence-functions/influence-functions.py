"""Influence functions and data attribution.

Predicts how the test loss changes when one training example is removed, using the gradient and
the inverse Hessian, and checks the prediction by really retraining without each example.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TARGET = "star"         # "star": loss at one test point, "all": mean loss on 400 new test points
STAR, STAR_CLASS = (0.6, 0.9), 1
METHOD = "influence"    # "influence": with the inverse Hessian, "gradient": plain gradient product
REMOVE = 20             # remove this many of the most harmful points and retrain
WRONG_LABELS = 0.2      # share of class B that is labelled A by mistake
PENALTY = 0.01          # lambda
N = 120
SEED = 0

rng = np.random.default_rng(SEED)


# --- data ---------------------------------------------------------------
def sample(n):
    c, u, v = np.arange(n) % 2, rng.normal(size=n), rng.normal(size=n)
    side = 2 * c - 1
    return np.c_[np.ones(n), 0.6 * side + 1.3 * u, 1.15 * side + 0.65 * u + 0.6 * v], c


X, truth = sample(N)
X_new, y_new = sample(400)
wrong = (truth == 1) & (rng.random(N) < WRONG_LABELS)
y = np.where(wrong, 0, truth)


# --- logistic regression, trained with Newton's method --------------------
def predict(X, w):
    return 1 / (1 + np.exp(-X @ w))


def loss(X, y, w):
    return np.mean(np.logaddexp(0, np.where(y == 1, -1, 1) * (X @ w)))


def hessian(w, keep):
    p = predict(X, w)
    return (X.T * (keep * p * (1 - p))) @ X / N + PENALTY * np.eye(3)


def train(keep, w, steps=8):
    """Minimise the loss over the examples with keep = 1. Every example always weighs 1/N."""
    for _ in range(steps):
        gradient = X.T @ (keep * (predict(X, w) - y)) / N + PENALTY * w
        w = w - np.linalg.solve(hessian(w, keep), gradient)
    return w


everyone = np.ones(N)
w = train(everyone, np.zeros(3), 15)

# --- the shortcut: one gradient per example, one inverse Hessian -----------
gradients = (predict(X, w) - y)[:, None] * X
H_inverse = np.linalg.inv(hessian(w, everyone))
X_test, y_test = (np.array([[1, *STAR]]), np.array([STAR_CLASS])) if TARGET == "star" else (X_new, y_new)
test_gradient = X_test.T @ (predict(X_test, w) - y_test) / len(y_test)
predicted = gradients @ (H_inverse @ test_gradient if METHOD == "influence" else test_gradient) / N
self_influence = np.sum(gradients @ H_inverse * gradients, axis=1) / N

# --- the honest way: train again without each example ---------------------
before = loss(X_test, y_test, w)
actual = np.array([loss(X_test, y_test, train(np.arange(N) != i, w, 4)) - before for i in range(N)])
if METHOD == "gradient":
    # it has no natural unit: stretch to fit
    predicted = predicted * (predicted @ actual) / (predicted @ predicted)

harmful = np.argsort(predicted)[:REMOVE]
harmful = harmful[predicted[harmful] < 0]
keep = everyone.copy()
keep[harmful] = 0
w_new = train(keep, w)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), width_ratios=[1.5, 1, 1], layout="constrained")
size = 20 + 300 * np.abs(predicted) / np.abs(predicted).max()
color = np.where(predicted >= 0, "tab:green", "tab:red")
for label, marker in ((0, "o"), (1, "s")):
    i = y == label
    ax[0].scatter(X[i, 1], X[i, 2], s=size[i], c=color[i], marker=marker, alpha=0.6,
                  label=f"class {'AB'[label]}",
                  edgecolors="k", linewidths=np.where(wrong[i], 2, 0))
x = np.array([-5, 5])
ax[0].plot(x, -(w[0] + w[1] * x) / w[2], "--", color="0.5", label="trained on all points")
ax[0].plot(x, -(w_new[0] + w_new[1] * x) / w_new[2], "k", label=f"without {len(harmful)} points")
if TARGET == "star":
    ax[0].plot(*STAR, "*", color="gold", mec="k", ms=20)
ax[0].set(title="red: harmful, green: helpful, ring: wrong label", xlim=(-5, 5), ylim=(-4, 4))
ax[0].legend(loc="lower right")
ax[1].scatter(predicted, actual, c=color, s=16)
ax[1].axline((0, 0), slope=1, color="0.5", ls="--")
ax[1].set(title="change of the loss, one dot per point", xlabel=f"shortcut ({METHOD})",
          ylabel="real retraining")
found = np.cumsum(wrong[np.argsort(-self_influence)]) / max(1, wrong.sum())
ax[2].plot(np.arange(1, N + 1) / N, found, color="C0", lw=2.5)
ax[2].plot([0, 1], [0, 1], "--", color="0.5")
ax[2].set(title="wrong labels found by self-influence", xlabel="share of the points checked",
          ylabel="share found")

print(f"test loss with all the data               {before:.3f}")
print(f"correlation of shortcut and retraining    {np.corrcoef(predicted, actual)[0, 1]:.3f}")
print(f"most harmful point: shortcut {predicted.min():+.3f}, retraining {actual[predicted.argmin()]:+.3f}")
print(f"without {len(harmful)} points: shortcut {predicted[harmful].sum():+.3f}, "
      f"retraining {loss(X_test, y_test, w_new) - before:+.3f}")
print(f"wrong labels among the removed points     {wrong[harmful].sum()} of {wrong.sum()}")
print(f"wrong labels in the first 20% of the list {found[N // 5 - 1]:.0%}")
accuracy = [np.mean((predict(X_new, v) > 0.5) == y_new) for v in (w, w_new)]
print(f"accuracy on new data                      {accuracy[0]:.1%} -> {accuracy[1]:.1%}")
plt.show()
