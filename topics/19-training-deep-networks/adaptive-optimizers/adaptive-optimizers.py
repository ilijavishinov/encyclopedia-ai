"""Adaptive optimizers compared.

Seven optimizers run down the same two-weight valley. Rotating the valley
separates those that rescale per weight from those that rescale per direction.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ROTATION = 45        # degrees between the valley and the weight axes
CONDITION = 1000     # steepest / flattest curvature
NOISE = 0.0          # size of the gradient noise, e.g. 0.1
STEPS = 100
SEED = 1

EPS = 1e-12
LEARNING_RATES = 10 ** np.arange(-3, 1.01, 0.2)


# Each optimizer is a function (gradient, memory, step) -> direction. `memory` is a dict it may write to.
def average(memory, key, value, beta):
    """Fading average: keep a share beta of the old value."""
    memory[key] = beta * memory.get(key, 0) + (1 - beta) * value
    return memory[key]


def momentum(g, mem, t):
    mem["m"] = 0.9 * mem.get("m", 0) + g
    return mem["m"]


def adagrad(g, mem, t):
    mem["sum"] = mem.get("sum", 0) + g**2
    return g / (np.sqrt(mem["sum"]) + EPS)


def rmsprop(g, mem, t):
    return g / (np.sqrt(average(mem, "v", g**2, 0.9)) + EPS)


def adamw(g, mem, t):    # no weight decay in this toy, so this is also Adam
    m = average(mem, "m", g, 0.9) / (1 - 0.9**t)
    v = average(mem, "v", g**2, 0.999) / (1 - 0.999**t)
    return m / (np.sqrt(v) + EPS)


def lion(g, mem, t):
    direction = np.sign(0.9 * mem.get("m", 0) + 0.1 * g)
    average(mem, "m", g, 0.99)
    return direction


def shampoo(g, mem, t):  # for a vector of weights: (sum of g g^T)^(-1/2) g
    mem["P"] = mem.get("P", 0) + np.outer(g, g)
    size, axes = np.linalg.eigh(mem["P"])
    return axes @ (axes.T @ g / np.sqrt(np.maximum(size, 0) + EPS))


def soap(g, mem, t):     # Adam, but in the eigenvector axes of the averaged g g^T
    _, axes = np.linalg.eigh(average(mem, "P", np.outer(g, g), 0.95))
    m = average(mem, "m", g, 0.9) / (1 - 0.9**t)
    v = average(mem, "v", (axes.T @ g)**2, 0.999) / (1 - 0.999**t)
    return axes @ (axes.T @ m / (np.sqrt(v) + EPS))


OPTIMIZERS = {"SGD + momentum": (momentum, "0.4"), "AdaGrad": (adagrad, "C3"), "RMSProp": (rmsprop, "C4"),
              "AdamW": (adamw, "C1"), "Lion": (lion, "C7"), "Shampoo": (shampoo, "C2"), "SOAP": (soap, "C0")}


def valley(degrees):
    """Curvature matrix H of the loss ½ wᵀHw, and the matrix that turns valley axes into weight axes."""
    a = np.deg2rad(degrees)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return turn @ np.diag([1 / CONDITION, 1]) @ turn.T, turn


def run(optimizer, lr, degrees, noise):
    H, turn = valley(degrees)
    w = turn @ np.array([-1.3, 1.0])    # start at the same place relative to the valley
    noise = noise * np.sqrt([1 / CONDITION, 1]) @ turn.T
    path, memory = [w], {}
    for t in range(1, STEPS + 1):
        g = H @ w + NOISE * noise[t - 1]
        w = w - lr * (1 - (t - 1) / STEPS) * optimizer(g, memory, t)    # learning rate falls linearly to 0
        if abs(w).sum() > 1e6:
            return np.array(path), 1e12
        path.append(w)
    return np.array(path), 0.5 * w @ H @ w + EPS


def tuned(optimizer, degrees):
    """Learning rate with the lowest average log loss over the noise draws."""
    draws = noises if NOISE > 0 else noises[:1]
    scores = [np.mean([np.log10(run(optimizer, lr, degrees, n)[1]) for n in draws]) for lr in LEARNING_RATES]
    return LEARNING_RATES[np.argmin(scores)], 10 ** min(scores)


# --- compute ------------------------------------------------------------
noises = np.random.default_rng(SEED).normal(size=(3, STEPS, 2))
angles = np.arange(0, 46, 15)
best = {name: tuned(f, ROTATION) for name, (f, _) in OPTIMIZERS.items()}
by_angle = {name: [tuned(f, a)[1] for a in angles] for name, (f, _) in OPTIMIZERS.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["valley", "valley"], ["steps", "angle"]], figsize=(9, 8.5),
                             height_ratios=[1.3, 1], layout="constrained")
H, _ = valley(ROTATION)
gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 240), np.linspace(-1.5, 1.5, 160))
loss = 0.5 * (H[0, 0] * gx**2 + 2 * H[0, 1] * gx * gy + H[1, 1] * gy**2)
ax["valley"].contourf(gx, gy, np.sqrt(loss), 20, cmap="Blues", vmax=2.2)
for name, (f, color) in OPTIMIZERS.items():
    path, _ = run(f, best[name][0], ROTATION, noises[0])
    ax["valley"].plot(*path.T, color=color, lw=1.6, label=name)
    losses = 0.5 * np.einsum("ti,ij,tj->t", path, H, path) + EPS
    ax["steps"].semilogy(losses, color=color, lw=1.5)
    ax["angle"].semilogy(angles, by_angle[name], "o-", color=color, lw=1.8, ms=4)
ax["valley"].plot(0, 0, "k+", ms=12, mew=2)
ax["valley"].set(title=f"paths in a valley rotated by {ROTATION}° (each optimizer at its best learning rate)",
                 xlabel="weight 1", ylabel="weight 2", aspect="equal", xlim=(-2.4, 2.4), ylim=(-1.5, 1.5))
ax["valley"].grid(False)
ax["valley"].legend(loc="lower right", frameon=True, facecolor="white")
ax["steps"].set(title="loss over the steps", xlabel="step", ylabel="loss", ylim=(3e-13, 10))
ax["angle"].set(title="final loss, tuned again for every rotation", xlabel="rotation (degrees)", ylim=(3e-13, 10))

print(f"rotation {ROTATION} degrees, condition number {CONDITION}, noise {NOISE}")
for name, (lr, final) in best.items():
    print(f"{name:<16} best learning rate {lr:<6.2g} final loss {final:.1e}")
plt.show()
