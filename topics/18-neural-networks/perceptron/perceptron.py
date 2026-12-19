"""Rosenblatt's perceptron: one line, corrected at every mistake.

Trains a single threshold neuron on two-dimensional points and shows how the decision line moves
until no mistakes are left (or never, if no straight line can separate the classes).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "separable"   # AND, OR, XOR, separable, overlapping
GAP = 0.25              # empty strip between the classes ("separable" only), 0 to 0.6
LEARNING_RATE = 0.2
MAX_EPOCHS = 300
SEED = 4

rng = np.random.default_rng(SEED)
GATES = {"AND": np.logical_and, "OR": np.logical_or, "XOR": np.logical_xor}


def make_data():
    if DATASET in GATES:                         # six noisy copies of each corner of the truth table
        corners = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 6, axis=0)
        X = 1.4 * corners - 0.7 + rng.normal(0, 0.08, (24, 2))
        return X, GATES[DATASET](corners[:, 0], corners[:, 1]).astype(int)
    angle = rng.uniform(0, np.pi)                # a random true line; the sign of s says which side
    X = rng.uniform(-1, 1, (5000, 2))
    s = X @ [np.cos(angle), np.sin(angle)] + 0.1
    if DATASET == "separable":
        keep = abs(s) >= GAP / 2                 # leave an empty strip around the true line
        X, s = X[keep], s[keep]
    else:
        s = s + rng.normal(0, 0.25, len(s))      # noisy labels: the classes overlap
    return X[:60], (s[:60] > 0).astype(int)


def predict(X, w, b):
    return (X @ w + b > 0).astype(int)


def train(X, y):
    """Visit the points one by one. Change the weights only when the prediction is wrong."""
    w, b = rng.normal(0, 0.3, 2), 0.0
    lines, mistakes = [(w.copy(), b)], []
    for _ in range(MAX_EPOCHS):
        wrong = 0
        for x_i, y_i in zip(X, y):
            error = y_i - predict(x_i, w, b)     # +1: should have fired, -1: should not, 0: correct
            if error:
                w = w + LEARNING_RATE * error * x_i
                b = b + LEARNING_RATE * error
                lines.append((w, b))
                wrong += 1
        mistakes.append(wrong)
        if wrong == 0:
            break
    return w, b, lines, mistakes


def draw_line(ax, w, b, **style):
    """All points with w·x + b = 0."""
    if np.any(w):
        foot = -b * w / (w @ w)                  # the point of the line closest to the origin
        along = np.array([-w[1], w[0]]) / np.linalg.norm(w)
        ax.plot(*np.transpose([foot - 4 * along, foot + 4 * along]), **style)


# --- compute ------------------------------------------------------------
X, y = make_data()
w, b, lines, mistakes = train(X, y)
wrong = predict(X, w, b) != y

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5), width_ratios=[1.1, 1], layout="constrained")
g = np.linspace(-1.2, 1.2, 300)
grid = np.stack(np.meshgrid(g, g), -1)
left.contourf(g, g, predict(grid, w, b), levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.14)
for k, (wk, bk) in enumerate(recent := lines[-7:-1]):
    draw_line(left, wk, bk, color="0.5", lw=1, alpha=(k + 2) / (len(recent) + 2),
              label="lines before the last corrections" if k == len(recent) - 1 else None)
draw_line(left, w, b, color="k", lw=2.5, label="final line w·x + b = 0")
for label, color in [(0, "C0"), (1, "C1")]:
    left.scatter(*X[y == label].T, s=35, color=color, edgecolor="white", lw=0.7, label=f"y = {label}")
if wrong.any():
    left.scatter(*X[wrong].T, marker="x", s=70, color="C7", label="misclassified")
left.set(title=f"{DATASET}: after {len(lines) - 1} corrections", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2),
         aspect="equal")
left.grid(False)
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=2)

right.bar(np.arange(1, len(mistakes) + 1), mistakes, 0.8 if len(mistakes) < 60 else 1.0, color="C7")
right.set(title="mistakes per pass through the data", xlabel="epoch", ylabel="mistakes")
right.xaxis.get_major_locator().set_params(integer=True)

print(f"dataset        {DATASET}, {len(y)} points")
print(f"weights        w = ({w[0]:.2f}, {w[1]:.2f}), b = {b:.2f}")
print(f"corrections    {len(lines) - 1} in {len(mistakes)} epochs")
print(f"misclassified  {wrong.sum()} of {len(y)}" + ("" if mistakes[-1] else "   (converged)"))
plt.show()
