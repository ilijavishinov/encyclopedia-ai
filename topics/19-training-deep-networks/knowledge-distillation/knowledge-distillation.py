"""Knowledge distillation: learning from a teacher's soft answers.

A student sees only a few labelled points. It is trained once on the hard
labels and once on the full class probabilities of a teacher that saw more data.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
ALPHA = 1.0           # weight on the teacher's soft targets, 0 to 1 (0 = hard labels only)
TEMPERATURE = 3.0     # τ: softens the probabilities, 1 to 10
LABELLED = 12         # labelled examples for the student, 4 to 80
POINT = 0             # training point whose probabilities are shown in the bar chart
STEPS = 1500
RUNS = 12             # data sets for the medians that are printed
SEED = 2
CENTERS = np.array([[-0.7, -0.6], [0.7, -0.6], [-0.2, 0.75], [0.55, 0.5]])    # one cloud per class
K = len(CENTERS)

# Both models are linear in the same features: 49 Gaussian bumps on a grid, plus a constant.
GRID = np.stack(np.meshgrid(np.arange(-1.5, 1.6, 0.5), np.arange(-1.5, 1.6, 0.5)), -1).reshape(-1, 2)


def features(X):
    squared_distance = ((X[:, None] - GRID)**2).sum(-1)
    return np.c_[np.exp(-squared_distance / 0.3), np.ones(len(X))]


def softmax(z, temperature=1.0):
    e = np.exp((z - z.max(1, keepdims=True)) / temperature)
    return e / e.sum(1, keepdims=True)


def train_teacher(F, y):
    """Softmax regression on hard labels."""
    W = np.zeros((F.shape[1], K))
    for _ in range(300):
        W -= 2.0 * (F.T @ (softmax(F @ W) - np.eye(K)[y]) / len(F) + 1e-3 * W)
    return W


def train_student(F, y, teacher_logits, alpha):
    """Gradient descent on α τ² KL(teacher ‖ student) + (1-α) cross-entropy(labels, student)."""
    W = np.zeros((F.shape[1], K))
    soft_targets = softmax(teacher_logits, TEMPERATURE)
    for _ in range(STEPS):
        z = F @ W
        soft = TEMPERATURE * (softmax(z, TEMPERATURE) - soft_targets)   # τ² from the loss, 1/τ from its slope
        hard = softmax(z) - np.eye(K)[y]
        W -= 1.0 * (F.T @ (alpha * soft + (1 - alpha) * hard) / len(F) + 2e-3 * W)
    return W


def accuracy(W, F, y):
    return np.mean((F @ W).argmax(1) == y)


def experiment(seed, alphas):
    """New data, a teacher trained on 200 points, students on LABELLED of them; 200 others for testing."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(400) % K)
    X = CENTERS[y] + rng.normal(0, 0.42, (400, 2))
    F = features(X)
    teacher = train_teacher(F[:200], y[:200])
    few = slice(0, LABELLED)
    students = [train_student(F[few], y[few], F[few] @ teacher, a) for a in alphas]
    return X, y, teacher, students, [accuracy(W, F[200:], y[200:]) for W in [teacher, *students]]


# --- compute ------------------------------------------------------------
X, y, teacher, students, scores = experiment(SEED, [0, ALPHA])
names = ["student, hard labels only", f"student, α = {ALPHA:g}, τ = {TEMPERATURE:g}"]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([[0, 1], ["bars", "bars"]], figsize=(9, 7.8), height_ratios=[1.6, 1],
                             layout="constrained")
g = np.linspace(-2, 2, 150)
class_colors = ListedColormap([f"C{k}" for k in range(K)])
plane = features(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2))
for i in (0, 1):
    region = (plane @ students[i]).argmax(1).reshape(150, 150)
    ax[i].imshow(region, origin="lower", extent=(-2, 2, -2, 2), cmap=class_colors, vmin=0, vmax=K - 1,
                 alpha=0.25)
    for k in range(K):
        ax[i].scatter(*X[200:][y[200:] == k].T, s=7, color=f"C{k}", alpha=0.6)
        ax[i].scatter(*X[:LABELLED][y[:LABELLED] == k].T, s=60, color=f"C{k}", edgecolor="k", lw=1.5)
    ax[i].plot(*X[POINT], "kx", ms=13, label="point in the bar chart")
    ax[i].set(title=f"{names[i]}: test accuracy {scores[i + 1]:.0%}", aspect="equal",
              xlabel="x₁", ylabel="x₂")
    ax[i].grid(False)
ax[0].legend(loc="lower left", frameon=True)

f = features(X[[POINT]])
bars = [("teacher, τ = 1", softmax(f @ teacher), "0.8"),
        (f"teacher, τ = {TEMPERATURE:g} (soft targets)", softmax(f @ teacher, TEMPERATURE), "C6"),
        (f"student, τ = {TEMPERATURE:g}", softmax(f @ students[1], TEMPERATURE), "C4")]
for i, (name, p, color) in enumerate(bars):
    ax["bars"].bar(np.arange(K) + 0.27 * (i - 1), p[0], 0.25, color=color, label=name)
ax["bars"].set(title=f"class probabilities for the marked point (true class {y[POINT]})",
               ylabel="probability", ylim=(0, 1), xticks=range(K),
               xticklabels=[f"class {k}" for k in range(K)])
ax["bars"].legend()

print(f"test accuracy with {LABELLED} labelled examples   this data   median of {RUNS} data sets")
every = np.array([experiment(SEED + i, [0, ALPHA])[-1] for i in range(RUNS)])
for name, score, median in zip(["teacher (200 examples)", *names], scores, np.median(every, axis=0)):
    print(f"{name:<42}{score:>9.1%}{median:>14.1%}")
print(f"distillation beats hard labels in {np.mean(every[:, 2] > every[:, 1]):.0%} of the data sets")
plt.show()
