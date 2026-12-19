"""Adversarial examples and adversarial training.

Trains the same small network twice, normally and on attacked inputs, then
moves every test point a little in the direction that raises the loss most.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPSILON = 0.15        # attack budget: largest change of any coordinate, 0 to 0.4
ATTACK = "pgd"        # fgsm (one step), pgd (10 smaller steps)
EXTRA_DIMENSIONS = 0  # extra input coordinates that are pure noise, 0 to 60
STEPS = 1500
HIDDEN, BATCH, LEARNING_RATE = 24, 32, 0.01
SEED = 2


def make_data(n, rng):
    """Two half moons in the first two coordinates; the other coordinates carry no information."""
    y, t = np.arange(n) % 2, rng.uniform(0, np.pi, n)
    moons = np.c_[np.where(y, 1 - np.cos(t), np.cos(t)) - 0.5, np.where(y, 0.5 - np.sin(t), np.sin(t)) - 0.25]
    moons = 0.45 * (0.85 * moons + rng.normal(0, 0.12, (n, 2)))
    return np.c_[moons, rng.normal(0, 0.3, (n, EXTRA_DIMENSIONS))], y


def score(p, X):
    return np.maximum(0, X @ p["W1"] + p["b1"]) @ p["w2"] + p["b2"]


def backprop(p, X, y):
    """Derivative of each example's loss with respect to the weights and with respect to its own input."""
    z = X @ p["W1"] + p["b1"]
    h = np.maximum(0, z)
    d = 1 / (1 + np.exp(-(h @ p["w2"] + p["b2"]))) - y
    dz = np.outer(d, p["w2"]) * (z > 0)
    weights = {"W1": X.T @ dz, "b1": dz.sum(0), "w2": h.T @ d, "b2": d.sum()}
    return weights, dz @ p["W1"].T


def attack(p, X, y, method=ATTACK, epsilon=EPSILON):
    """Same gradient as in training, but used to change the input, upwards in loss."""
    if method == "fgsm":
        return X + epsilon * np.sign(backprop(p, X, y)[1])
    moved = X.copy()
    for _ in range(10):
        moved += 2.5 * epsilon / 10 * np.sign(backprop(p, moved, y)[1])
        moved = np.clip(moved, X - epsilon, X + epsilon)      # back into the allowed box
    return moved


def train(X, y, adversarial, rng):
    d = X.shape[1]
    p = {"W1": rng.normal(0, np.sqrt(2 / d), (d, HIDDEN)), "b1": np.zeros(HIDDEN),
         "w2": rng.normal(0, 0.3, HIDDEN), "b2": 0.0}
    m, v = dict.fromkeys(p, 0), dict.fromkeys(p, 0)
    for step in range(1, STEPS + 1):
        i = rng.integers(0, len(X), BATCH)
        inputs = attack(p, X[i], y[i], "pgd") if adversarial else X[i]   # min-max: train on the worst case
        for k, g in backprop(p, inputs, y[i])[0].items():
            m[k] = 0.9 * m[k] + 0.1 * g / BATCH
            v[k] = 0.999 * v[k] + 0.001 * (g / BATCH)**2
            p[k] = p[k] - LEARNING_RATE * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
    return p


def correct(p, X):
    return (score(p, X) > 0) == y_test


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
(X, y), (X_test, y_test) = make_data(200, rng), make_data(200, rng)
networks = {"standard training": train(X, y, False, rng), "adversarial training": train(X, y, True, rng)}
budgets = np.linspace(0, 0.4, 21)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([[0, 1], ["curve", "curve"]], figsize=(10, 7.5), height_ratios=[1.5, 1],
                             layout="constrained")
gx, gy = np.meshgrid(np.linspace(-0.7, 0.95, 150), np.linspace(-0.6, 0.75, 150))
plane = np.c_[gx.ravel(), gy.ravel(), np.zeros((gx.size, EXTRA_DIMENSIONS))]
print(f"{f'input dimension {X.shape[1]}, ε = {EPSILON:g}':<30}  clean   FGSM    PGD"
      "   ε·‖w‖₁ (mean of layer 1)")
for i, (name, p) in enumerate(networks.items()):
    z = score(p, plane).reshape(gx.shape)
    ax[i].contourf(gx, gy, z > 0, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.2)
    ax[i].contour(gx, gy, z, levels=[0], colors="k")
    moved = attack(p, X_test, y_test)
    flipped = correct(p, X_test) & ~correct(p, moved)
    for c in (0, 1):
        ax[i].scatter(*X_test[y_test == c, :2].T, s=9, color=f"C{c}", label=f"class {c}")
    ax[i].quiver(*X_test[flipped, :2].T, *(moved - X_test)[flipped, :2].T, angles="xy", scale_units="xy",
                 scale=1, color="C7", width=0.003, label="attack that flipped the answer")
    clean, attacked = correct(p, X_test).mean(), correct(p, moved).mean()
    ax[i].set(title=f"{name}: accuracy {clean:.0%}, attacked {attacked:.0%}",
              aspect="equal", xlabel="x₁", ylabel="x₂")
    ax["curve"].plot(budgets, [correct(p, attack(p, X_test, y_test, epsilon=e)).mean() for e in budgets],
                     color=["C7", "C5"][i], lw=2, label=name)
    fgsm, pgd = (correct(p, attack(p, X_test, y_test, method)).mean() for method in ("fgsm", "pgd"))
    print(f"{name:<30}" + "".join(f"{a:>7.1%}" for a in (clean, fgsm, pgd))
          + f"{EPSILON * abs(p['W1']).sum(0).mean():>9.2f}")
ax[0].legend(loc="upper right", frameon=True)
ax["curve"].axvline(EPSILON, color="0.6", ls=":", label="budget ε used above")
ax["curve"].set(xlabel="attack budget ε", ylabel=f"test accuracy under {ATTACK.upper()}", ylim=(0, 1.03))
ax["curve"].legend()
plt.show()
