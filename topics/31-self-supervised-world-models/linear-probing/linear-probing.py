"""Linear probing or fine-tuning? Two ways to reuse a pretrained network.

A small network is pretrained on a related task, then adapted to a new one with
labels from the left half of the plane only. The right half shows what each way
does to inputs unlike the training data (out of distribution, OOD).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MISMATCH = 30          # angle between the pretraining task and the new task, 0 to 90 degrees
LABELS = 128           # labelled examples of the new task, 4 to 256
HEAD_SCALE = 1.0       # size of the random head that plain fine-tuning starts from, 0 to 3
FINE_TUNE_STEPS = 400
SEED = 9

HIDDEN = 16
rng = np.random.default_rng(SEED)


def label(X, degrees=0):
    """Class 1 lies above a wavy line; the pretraining task uses the same line, rotated."""
    a = np.radians(degrees)
    u, v = X @ [np.cos(a), np.sin(a)], X @ [-np.sin(a), np.cos(a)]
    return (v > 0.7 * np.sin(1.7 * u)).astype(float)


def points(n, left, right):
    return np.c_[rng.uniform(left, right, n), rng.uniform(-2, 2, n)]


def sigmoid(z):
    return 1 / (1 + np.exp(-z.clip(-50, 50)))


def features(model, X):
    return np.tanh(X @ model["W"] + model["b"])


def predict(model, X):
    return sigmoid(features(model, X) @ model["v"] + model["c"])


def gradients(model, X, y):
    """Backpropagation for the cross-entropy loss."""
    h = features(model, X)
    error = (sigmoid(h @ model["v"] + model["c"]) - y) / len(y)
    d_hidden = np.outer(error, model["v"]) * (1 - h**2)      # the head v scales it: random head, random edits
    return {"W": X.T @ d_hidden, "b": d_hidden.sum(0), "v": h.T @ error, "c": error.sum()}


def pretrain(steps=1500, lr=0.02):
    """The source task covers the whole plane. Trained with Adam on small batches."""
    X = points(800, -2, 2)
    y = label(X, MISMATCH)
    model = {"W": rng.normal(0, 2**-0.5, (2, HIDDEN)), "b": np.zeros(HIDDEN),
             "v": rng.normal(0, HIDDEN**-0.5, HIDDEN), "c": 0.0}
    m, s = dict.fromkeys(model, 0), dict.fromkeys(model, 0)
    for t in range(1, steps + 1):
        batch = rng.integers(0, len(X), 32)
        for k, g in gradients(model, X[batch], y[batch]).items():
            m[k] = 0.9 * m[k] + 0.1 * g
            s[k] = 0.999 * s[k] + 0.001 * g**2
            model[k] = model[k] - lr * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
    return model


def linear_probe(model, steps=600, lr=0.5):
    """Logistic regression on the frozen features: only the head (v, c) is fitted."""
    h, v, c = features(model, X_train), np.zeros(HIDDEN), 0.0
    for _ in range(steps):
        error = (sigmoid(h @ v + c) - y_train) / len(y_train)
        v, c = v - lr * (h.T @ error + 1e-3 * v), c - lr * error.sum()
    return {**model, "v": v, "c": c}


def fine_tune(model, lr=0.2):
    """Plain gradient descent on all weights."""
    for _ in range(FINE_TUNE_STEPS):
        g = gradients(model, X_train, y_train)
        model = {k: model[k] - lr * g[k] for k in model}
    return model


# --- pretrain, then adapt in three ways ---------------------------------
pretrained = pretrain()
X_train = points(LABELS, -2, 0)                              # labels exist for the left half only
y_train = label(X_train)
random_head = {**pretrained, "v": rng.normal(0, HEAD_SCALE, HIDDEN), "c": 0.0}
probe = linear_probe(pretrained)
models = {"linear probe": probe, "fine-tuning": fine_tune(random_head), "LP-FT": fine_tune(probe)}

tests = {"ID": points(4000, -2, 0), "OOD": points(4000, 0, 2)}
accuracy = {name: [np.mean((predict(model, X) > 0.5) == label(X)) for X in tests.values()]
            for name, model in models.items()}

# --- draw ---------------------------------------------------------------
fig, (plane, bars) = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=[1.5, 1], layout="constrained")
g = np.linspace(-2, 2, 200)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
plane.axvspan(0, 2, color="0.5", alpha=0.15, lw=0)
for c, color in [(0, "C4"), (1, "C6")]:
    plane.scatter(*X_train[y_train == c].T, s=16, color=color, edgecolor="w", lw=0.4,
                  label=f"class {c} label")
plane.plot(g, 0.7 * np.sin(1.7 * g), "k--", lw=1.5, label="true boundary")
for (name, model), color in zip(models.items(), ["C0", "C1", "C2"]):
    plane.contour(g, g, predict(model, grid).reshape(200, 200), levels=[0.5], colors=color, linewidths=2.2)
    plane.plot([], [], color=color, lw=2.2, label=name)
for x, text in [(-1, "ID: labels here"), (1, "OOD: test only")]:
    plane.text(x, 1.8, text, ha="center", bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 2})
plane.set(title="decision boundaries", xlabel="x1", ylabel="x2", aspect="equal", xlim=(-2, 2), ylim=(-2, 2))
plane.grid(False)
plane.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)
at = np.arange(3)
for offset, k, name, alpha in [(-0.19, 0, "in distribution", 1), (0.19, 1, "out of distribution", 0.45)]:
    values = [a[k] for a in accuracy.values()]
    drawn = bars.bar(at + offset, values, 0.36, color=["C0", "C1", "C2"], alpha=alpha)
    bars.bar_label(drawn, [f"{v:.0%}" for v in values], fontsize=8.5)
bars.set(title="test accuracy (left bar: ID, pale bar: OOD)", xticks=at, xticklabels=accuracy,
         ylim=(0.4, 1.03))
bars.yaxis.set_major_formatter("{x:.0%}")

for name, (inside, outside) in accuracy.items():
    moved = np.sqrt(sum(np.sum((models[name][k] - pretrained[k])**2) for k in "Wb"))
    print(f"{name:<13} ID {inside:4.0%}   OOD {outside:4.0%}   features moved by {moved:.2f}")
plt.show()
