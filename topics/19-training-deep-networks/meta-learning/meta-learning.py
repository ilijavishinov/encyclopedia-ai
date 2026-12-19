"""Meta-learning: learning to learn (MAML).

Every task is a sine wave with its own height and shift. MAML trains the starting
weights of a small network so that one gradient step on a few points fits a new
wave. Compared with ordinary pretraining and with random weights.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
META_STEPS = 1000      # meta-training steps, 150 to 3000
GRADIENT_STEPS = 1     # steps on the new task in the top panels, 0 to 10
SHOTS = 5              # examples of the new task, 1 to 20
HEIGHT, SHIFT = 2.5, 2.2   # the new task: HEIGHT * sin(x + SHIFT)
FIRST_ORDER = False    # True: skip the second derivatives
SEED = 1

HIDDEN, INNER_RATE, TASKS, TRAIN_SHOTS, TEST_TASKS, MAX_STEPS = 32, 0.03, 8, 10, 200, 10


def forward(net, x):
    """Network 1 -> 32 -> 32 -> 1 (tanh). x: (tasks, points). Weights may differ per task (leading axis)."""
    W1, b1, W2, b2, W3, b3 = net
    h1 = np.tanh(x[..., None] @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    return h1, h2, (h2 @ W3 + b3)[..., 0]


def gradient(net, x, y):
    """Gradient of the mean squared error of every task, by backpropagation."""
    h1, h2, out = forward(net, x)
    e3 = (2 * (out - y) / x.shape[1])[..., None]
    e2 = e3 @ net[4].swapaxes(-1, -2) * (1 - h2**2)
    e1 = e2 @ net[2].swapaxes(-1, -2) * (1 - h1**2)
    grads = []
    for layer_input, e in [(x[..., None], e1), (h1, e2), (h2, e3)]:
        grads += [layer_input.swapaxes(1, 2) @ e, e.sum(1, keepdims=True)]
    return grads


def step(net, direction, size):
    return [p - size * d for p, d in zip(net, direction)]


def new_network(rng):
    n = HIDDEN
    shapes_and_scales = [((1, 1, n), 1), ((1, 1, n), 2), ((1, n, n), 1.2 / n**0.5), ((1, 1, n), 0),
                         ((1, n, 1), 1 / n**0.5), ((1, 1, 1), 0)]
    return [rng.normal(0, 1, shape) * scale for shape, scale in shapes_and_scales]


def new_tasks(rng, n):
    height, shift = 0.5 + 3 * rng.random((n, 1)), np.pi * rng.random((n, 1))
    return lambda x: height * np.sin(x + shift)


class Adam:
    def __init__(self, net):
        self.m, self.v, self.t = [np.zeros_like(p) for p in net], [np.zeros_like(p) for p in net], 0

    def update(self, net, grads):
        self.t += 1
        clip = min(1, 10 / np.sqrt(sum((g**2).sum() for g in grads)))
        for p, g, m, v in zip(net, grads, self.m, self.v):
            m += 0.1 * (clip * g - m)
            v += 0.001 * ((clip * g)**2 - v)
            p -= 0.003 * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def maml_gradient(net, xs, ys, xq, yq):
    """Gradient of the query loss AFTER one inner step, with respect to the weights BEFORE it."""
    adapted = step(net, gradient(net, xs, ys), INNER_RATE)
    g = gradient(adapted, xq, yq)
    if not FIRST_ORDER:
        # chain rule: (I - rate * Hessian) g. Hessian times g = change of the support gradient along g
        size = np.sqrt(sum((gi**2).sum((1, 2), keepdims=True) for gi in g))
        eps = 1e-3 / (size + 1e-12)
        ahead, behind = gradient(step(net, g, -eps), xs, ys), gradient(step(net, g, eps), xs, ys)
        g = [gi - INNER_RATE * (a - b) / (2 * eps) for gi, a, b in zip(g, ahead, behind)]
    return [gi.mean(0, keepdims=True) for gi in g]        # average over the tasks


def adapt(net, x, y, steps):
    """Ordinary gradient descent on the few examples. Returns the weights after 0, 1, ... steps."""
    nets = [net]
    for _ in range(steps):
        nets.append(step(nets[-1], gradient(nets[-1], x, y), INNER_RATE))
    return nets


# --- meta-training ------------------------------------------------------
rng = np.random.default_rng(SEED)
start = new_network(rng)
maml, pretrained = [p.copy() for p in start], [p.copy() for p in start]
adam_maml, adam_pre = Adam(maml), Adam(pretrained)
for _ in range(META_STEPS):
    wave = new_tasks(rng, TASKS)
    support, query = rng.uniform(-5, 5, (2, TASKS, TRAIN_SHOTS))
    adam_maml.update(maml, maml_gradient(maml, support, wave(support), query, wave(query)))
    adam_pre.update(pretrained, [g.mean(0, keepdims=True) for g in gradient(pretrained, query, wave(query))])

# --- test on tasks never seen before --------------------------------------
wave = new_tasks(rng, TEST_TASKS)
few, many = rng.uniform(-5, 5, (TEST_TASKS, SHOTS)), np.tile(np.linspace(-4.8, 4.8, 25), (TEST_TASKS, 1))
starts = {"MAML start": maml, "pretrained start": pretrained, "random start": start}
curves = {name: [np.mean((forward(n, many)[2] - wave(many))**2)
                 for n in adapt(net, few, wave(few), MAX_STEPS)]
          for name, net in starts.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["MAML start", "pretrained start"], ["curve", "curve"]], figsize=(9, 7),
                             layout="constrained")
grid, points = np.linspace(-5, 5, 200), rng.uniform(-5, 5, SHOTS)
for name, color in [("MAML start", "C0"), ("pretrained start", "C1")]:
    nets = adapt(starts[name], points[None], HEIGHT * np.sin(points + SHIFT)[None], GRADIENT_STEPS)
    ax[name].plot(grid, HEIGHT * np.sin(grid + SHIFT), "--", color="0.5", label="the new task")
    ax[name].plot(grid, forward(nets[0], grid[None])[2][0], color=color, alpha=0.4, label="before adapting")
    ax[name].plot(grid, forward(nets[-1], grid[None])[2][0], color=color, lw=2.5,
                  label=f"after {GRADIENT_STEPS} step(s)")
    ax[name].plot(points, HEIGHT * np.sin(points + SHIFT), "ko", ms=6, label=f"its {SHOTS} example(s)")
    ax[name].set(title=name, xlabel="x", ylim=(-4.5, 4.5))
    ax[name].legend(loc="upper right")
for (name, curve), color in zip(curves.items(), ["C0", "C1", "C6"]):
    ax["curve"].plot(curve, "o-", color=color, ms=4, label=name)
ax["curve"].set(title=f"average over {TEST_TASKS} unseen tasks, {SHOTS} example(s) each, "
                      f"{META_STEPS} meta-training steps",
                xlabel="gradient steps on the new task", ylabel="mean squared error", ylim=(0, None))
ax["curve"].legend(loc="center right")

print(f"mean squared error on {TEST_TASKS} new tasks, {SHOTS} example(s)")
print("gradient steps        0      1      2      5     10")
for name, curve in curves.items():
    print(f"{name:<17}" + "".join(f"{curve[i]:7.2f}" for i in [0, 1, 2, 5, 10]))
plt.show()
