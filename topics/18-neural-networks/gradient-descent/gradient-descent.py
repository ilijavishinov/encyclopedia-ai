"""Gradient descent, momentum, RMSProp and Adam on the same surface.

Runs the four optimizers from one starting point on a two-dimensional loss surface and compares
their paths and their losses.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SURFACE = "narrow valley"  # narrow valley, rosenbrock, saddle, himmelblau
LEARNING_RATE = 0.1        # the page's slider goes from 0.001 to 1
BETA = 0.9                 # memory of momentum and of Adam's average gradient
NOISE = 0.0                # random error in every gradient, as with mini-batches; 0 to 3
STEPS = 40
START = None               # e.g. (2.0, 1.0); None = the starting point of the surface
SEED = 1                   # only matters if NOISE > 0

SURFACES = {   # name: (function, x range, y range, starting point, lowest value or None)
    "narrow valley": (lambda x, y: 0.2 * x**2 + 6 * y**2, (-3, 3), (-2, 2), (-2.7, 1.2), 0),
    "rosenbrock": (lambda x, y: (1 - x) ** 2 + 20 * (y - x**2) ** 2, (-2, 2), (-1, 3), (-1.6, 2.5), 0),
    "saddle": (lambda x, y: 0.3 * x**4 - x**2 + 1.5 * y**2 + 0.4 * x + 1.2,
               (-2.5, 2.5), (-2, 2), (0.15, 1.6), None),
    "himmelblau": (lambda x, y: ((x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2) / 30,
                   (-5, 5), (-5, 5), (0, 0), 0),
}
loss, xlim, ylim, default_start, lowest = SURFACES[SURFACE]


def gradient(p, h=1e-5):
    """Slope in x and in y, from two nearby values each."""
    x, y = p
    return np.array([loss(x + h, y) - loss(x - h, y), loss(x, y + h) - loss(x, y - h)]) / (2 * h)


# Each optimizer turns the gradient g into a step. `memory` is its private state, t counts from 1.
def gd(g, memory, t):
    return LEARNING_RATE * g


def momentum(g, memory, t):
    memory["v"] = BETA * memory.get("v", 0) + g                      # velocity: fading sum of gradients
    return LEARNING_RATE * memory["v"]


def rmsprop(g, memory, t):
    memory["s"] = 0.9 * memory.get("s", 0) + 0.1 * g**2              # typical squared size per direction
    return LEARNING_RATE * g / (np.sqrt(memory["s"]) + 1e-8)


def adam(g, memory, t):
    memory["m"] = BETA * memory.get("m", 0) + (1 - BETA) * g         # average gradient
    memory["s"] = 0.999 * memory.get("s", 0) + 0.001 * g**2          # average squared gradient
    m_hat = memory["m"] / (1 - BETA**t)                              # both start at 0: correct for that
    s_hat = memory["s"] / (1 - 0.999**t)
    return LEARNING_RATE * m_hat / (np.sqrt(s_hat) + 1e-8)


def run(optimizer, rng):
    p, memory = np.array(START or default_start, float), {}
    path = [p]
    for t in range(1, STEPS + 1):
        g = gradient(p) + NOISE * rng.normal(size=2)
        p = p - optimizer(g, memory, t)
        path.append(p)
        if abs(p).max() > 1e3:                                       # diverged
            break
    return np.array(path)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
optimizers = {"GD": (gd, "C7"), "Momentum": (momentum, "C0"),
              "RMSProp": (rmsprop, "C2"), "Adam": (adam, "C6")}
paths = {name: run(f, rng) for name, (f, _) in optimizers.items()}
losses = {name: loss(*path.T) for name, path in paths.items()}
floor = min(l.min() for l in losses.values()) - 1e-3 if lowest is None else lowest

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8.5), height_ratios=[1.9, 1], layout="constrained")
X, Y = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
Z = loss(X, Y)
depth = ((Z - Z.min()) / (Z.max() - Z.min())) ** 0.35                # the power shows the valley floor
top.imshow(depth, origin="lower", extent=(*xlim, *ylim), vmax=1.5, aspect="auto")
top.contour(X, Y, Z, levels=0.02 * 1.8 ** np.arange(14), colors="k", linewidths=0.6, alpha=0.35)
for name, (_, color) in optimizers.items():
    top.plot(*paths[name].T, ".-", color=color, lw=1.8, ms=5, label=name)
    bottom.semilogy(np.maximum(losses[name] - floor, 1e-7), color=color, lw=1.8, label=name)
top.plot(*paths["GD"][0], "kX", ms=10, label="start")
top.set(title=f"{SURFACE}, learning rate {LEARNING_RATE}", xlim=xlim, ylim=ylim)
top.grid(False)
top.legend(loc="lower right", frameon=True)
bottom.set(title="loss above the minimum", xlabel="step", ylim=(1e-7, 1e2))
bottom.legend(loc="lower left", ncols=4)

print(f"{SURFACE}, learning rate {LEARNING_RATE}, {STEPS} steps")
for name, path in paths.items():
    diverged = abs(path[-1]).max() > 1e3
    end = f"diverged after {len(path) - 1} steps" if diverged else f"loss {losses[name][-1]:.4g}"
    print(f"{name:<10}{end:<28}" + ("" if diverged else f"at ({path[-1][0]:.3f}, {path[-1][1]:.3f})"))
plt.show()
