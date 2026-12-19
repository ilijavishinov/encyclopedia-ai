"""Logistic regression.

Trains a linear score with gradient descent on the cross-entropy loss and shows
the decision boundary, the points on the sigmoid curve and the falling loss.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SEPARATION = 0.4     # distance between the classes, 0 .. 1
LEARNING_RATE = 1.0  # 0.05 .. 5
L2 = 0.001           # strength of the penalty that keeps the weights small, 0 .. 0.2
STEPS = 3000
N = 80               # points in total, half of them in each class
SEED = 0

# --- data: two Gaussian clouds on either side of the origin --------------
rng = np.random.default_rng(SEED)
y = np.arange(N) % 2
X = np.where(y == 1, 1, -1)[:, None] * SEPARATION * 0.7 + rng.normal(0, 0.28, (N, 2))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def loss(w, b):
    """Cross-entropy + penalty. log(1 + e^z) - y z is -log p of the true label, without overflow."""
    z = X @ w + b
    return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * L2 * w @ w


# --- train: gradient = (prediction - label) times input, averaged --------
w, b = np.zeros(2), 0.0
history = []
for step in range(STEPS):
    error = sigmoid(X @ w + b) - y
    w = w - LEARNING_RATE * (X.T @ error / N + L2 * w)
    b = b - LEARNING_RATE * error.mean()
    history.append(loss(w, b))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "sigmoid"], ["plane", "loss"]], figsize=(10.5, 5.4),
                             width_ratios=[1.35, 1], layout="constrained")
g = np.linspace(-1.4, 1.4, 250)
grid = np.stack(np.meshgrid(g, g), -1)
p = sigmoid(grid @ w + b)
extent = [-1.4, 1.4, -1.4, 1.4]
ax["plane"].imshow(p, origin="lower", extent=extent, cmap="RdBu_r", vmin=-0.3, vmax=1.3, alpha=0.5)
lines = ax["plane"].contour(g, g, p, levels=[0.1, 0.5, 0.9], colors="k", linewidths=[1, 2.5, 1],
                            linestyles=["--", "-", "--"])
ax["plane"].clabel(lines, fmt=lambda v: f"p = {v:g}")
for c in (0, 1):
    ax["plane"].scatter(*X[y == c].T, color=f"C{c}", edgecolor="white", s=32, label=f"class {c}")
length = np.linalg.norm(w)
on_boundary = -b * w / length**2           # the boundary point closest to the origin
ax["plane"].annotate("", on_boundary + 0.45 * w / length, on_boundary, arrowprops=dict(arrowstyle="-|>", color="k", lw=2))
ax["plane"].text(*(on_boundary + 0.52 * w / length), "w", weight="bold", ha="center", va="center")
ax["plane"].grid(False)
ax["plane"].set(title="predicted probability of class 1", xlabel="x₁", ylabel="x₂", xlim=(-1.4, 1.4))
ax["plane"].legend(loc="upper left", frameon=True)

z = X @ w + b
edge = 1.05 * max(4, abs(z).max())
curve = np.linspace(-edge, edge, 300)
ax["sigmoid"].plot(curve, sigmoid(curve), "k", lw=2)
jitter = rng.uniform(-0.04, 0.04, N)       # only to keep the dots apart
for c in (0, 1):
    ax["sigmoid"].scatter(z[y == c], (y + jitter)[y == c], color=f"C{c}", s=14)
ax["sigmoid"].set(title="every point at its score", xlabel="score z = w·x + b", yticks=[0, 0.5, 1])
ax["loss"].semilogx(np.arange(1, STEPS + 1), history, color="C0", lw=2)
ax["loss"].set(title="training loss (cross-entropy + penalty)", xlabel="step (log scale)", ylim=(0, None))

print(f"weights        w = ({w[0]:.2f}, {w[1]:.2f}), b = {b:.2f}, length of w {length:.2f}")
print(f"loss           {history[-1]:.4f} (all-zero weights: {np.log(2):.4f})")
print(f"accuracy       {np.mean((z > 0) == y):.1%}")
print(f"odds           multiplied by {np.exp(0.1 * w[0]):.2f} when x₁ grows by 0.1, by {np.exp(0.1 * w[1]):.2f} for x₂")
plt.show()
