"""Continual learning & catastrophic forgetting.

A small network learns five pieces of a curve one after another. Compares naive
fine-tuning with equal springs, elastic weight consolidation (EWC), replay and
joint training.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "naive"     # naive, equal springs, EWC, replay, joint (shown in detail)
STRENGTH = 1.0       # spring strength lambda, 0.01 to 10000
MEMORY = 3           # stored examples per task for replay, 1 to 10
RUNS = 8             # independent data sets and networks, trained side by side
SEED = 1

TASKS, HIDDEN, BATCH, STEPS, LEARNING_RATE = 5, 24, 10, 250, 0.01
METHODS = ["naive", "equal springs", "EWC", "replay", "joint"]
grid = np.linspace(-1, 1, 101)


def truth(x):
    return 0.8 * np.sin(1.3 * np.pi * x + 0.4) + 0.25 * np.sin(7 * x)


def forward(net, x):
    """Network 1 -> 24 -> 24 -> 1 with tanh. Every array has a leading axis: one network per run."""
    W1, b1, W2, b2, w3, b3 = net
    h1 = np.tanh(x[..., None] @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    return h1, h2, (h2 @ w3 + b3)[..., 0]


def per_example_gradients(net, x, d):
    """Backpropagation. d = derivative of the loss with respect to each output, shape (runs, examples)."""
    W2, w3 = net[2], net[4]
    h1, h2, _ = forward(net, x)
    e2 = d[..., None] * w3.swapaxes(1, 2) * (1 - h2**2)   # error signal at the second hidden layer
    e1 = (e2 @ W2.swapaxes(1, 2)) * (1 - h1**2)           # ... and at the first
    return [(x[..., None], e1), (None, e1), (h1, e2), (None, e2), (h2, d[..., None]), (None, d[..., None])]


def summed(parts, power=1):
    """Add the per-example gradients (power=1) or their squares (power=2) over the examples."""
    return [np.sum(e**power, axis=1, keepdims=True) if a is None else (a**power).swapaxes(1, 2) @ e**power
            for a, e in parts]


def train(method, rng):
    """Train on the tasks in turn. Returns the fitted curve of every run after every task."""
    n = HIDDEN
    net = [rng.normal(0, 1.5, (RUNS, 1, n)), rng.normal(0, 1, (RUNS, 1, n)),
           rng.normal(0, 1.5 / n**0.5, (RUNS, n, n)),
           np.zeros((RUNS, 1, n)), rng.normal(0, 1.5 / n**0.5, (RUNS, n, 1)), np.zeros((RUNS, 1, 1))]
    stiffness, anchor = [np.zeros_like(p) for p in net], [np.zeros_like(p) for p in net]
    row = np.arange(RUNS)[:, None]
    memory_x, memory_y, curves = np.empty((RUNS, 0)), np.empty((RUNS, 0)), []
    for k in range(TASKS):
        first = 0 if method == "joint" else k
        pool_x, pool_y = X[:, first:k + 1].reshape(RUNS, -1), Y[:, first:k + 1].reshape(RUNS, -1)
        m, v = [np.zeros_like(p) for p in net], [np.zeros_like(p) for p in net]
        for step in range(1, STEPS + 1):
            pick = rng.integers(pool_x.shape[1], size=(RUNS, BATCH))
            bx, by = pool_x[row, pick], pool_y[row, pick]
            if method == "replay" and k > 0:              # mix in as many remembered examples
                old = rng.integers(memory_x.shape[1], size=(RUNS, BATCH))
                bx, by = np.c_[bx, memory_x[row, old]], np.c_[by, memory_y[row, old]]
            error = forward(net, bx)[2] - by
            grads = summed(per_example_gradients(net, bx, 2 * error / bx.shape[1]))
            for p, g, mi, vi, s, a in zip(net, grads, m, v, stiffness, anchor):
                g = g + 2 * STRENGTH * (s * p - a)        # gradient of sum_j F_j (p - p_j)^2
                mi += 0.1 * (g - mi)
                vi += 0.001 * (g**2 - vi)
                p -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
        if method in ("EWC", "equal springs"):     # importance = mean squared sensitivity of the output
            F = [f / X.shape[2] for f in summed(per_example_gradients(net, X[:, k], np.ones_like(X[:, k])),
                                                power=2)]
            if method == "equal springs":
                average = sum(f.sum((1, 2)) for f in F) / sum(f[0].size for f in F)
                F = [np.broadcast_to(average[:, None, None], f.shape) for f in F]
            for s, a, f, p in zip(stiffness, anchor, F, net):
                s += f
                a += f * p
        keep = rng.permuted(np.tile(np.arange(X.shape[2]), (RUNS, 1)), axis=1)[:, :MEMORY]
        memory_x, memory_y = np.c_[memory_x, X[:, k][row, keep]], np.c_[memory_y, Y[:, k][row, keep]]
        curves.append(forward(net, np.tile(grid, (RUNS, 1)))[2])
    return np.array(curves)                               # (tasks, runs, grid)


def error_matrix(curves):
    """Root mean squared error, [after task, run, on task]."""
    piece = np.minimum(((grid + 1) / 2 * TASKS).astype(int), TASKS - 1)
    return np.stack([np.sqrt(((curves - truth(grid))[..., piece == k]**2).mean(-1)) for k in range(TASKS)],
                    -1)


# --- data: 20 noisy points on each piece of the curve ---------------------
X = np.tile(((np.arange(TASKS * 20) + 0.5) / (TASKS * 10) - 1).reshape(TASKS, 20), (RUNS, 1, 1))
Y = truth(X) + np.random.default_rng(SEED).normal(0, 0.05, X.shape)

# --- compute (all methods start from the same networks) -------------------
curves = {name: train(name, np.random.default_rng(SEED + 100)) for name in METHODS}
E = {name: error_matrix(c) for name, c in curves.items()}
final = {name: e[-1].mean(-1) for name, e in E.items()}
shown = int(np.argsort(final[METHOD])[RUNS // 2])         # draw a typical run

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
for k, ax in enumerate(top.subplots(1, TASKS, sharey=True)):
    ax.axvspan(-1 + 2 * k / TASKS, -1 + 2 * (k + 1) / TASKS, color="C1", alpha=0.15)
    ax.plot(grid, truth(grid), "--", color="0.5", lw=1)
    ax.plot(X[shown, k], Y[shown, k], "o", ms=3, color="C1")
    ax.plot(grid, curves[METHOD][k, shown], "k", lw=2)
    ax.set(title=f"after task {k + 1}", xticks=[-1, 0, 1], ylim=(-1.8, 1.8), xlabel="x")
top.suptitle(f"{METHOD}: the network (black) and the true curve (dashed). Shaded: the data it has just seen",
             fontsize=11)
left, right = bottom.subplots(1, 2)
table = np.where(np.tri(TASKS, dtype=bool), E[METHOD][:, shown], np.nan)
left.imshow(table, cmap="Reds", vmin=0, vmax=1.2)
for r in range(TASKS):
    for k in range(r + 1):
        left.text(k, r, f"{table[r, k]:.2f}", ha="center", va="center", fontsize=9)
left.set(title=f"error on every task ({METHOD})", xticks=range(TASKS),
         xticklabels=[f"task {k + 1}" for k in range(TASKS)],
         yticks=range(TASKS), yticklabels=[f"after {k + 1}" for k in range(TASKS)])
left.grid(False)
for i, name in enumerate(METHODS):
    right.barh(-i, final[name].mean(), color="C7" if name == METHOD else "C0", alpha=0.75)
    right.plot(final[name], np.full(RUNS, -i), "k.", ms=5)
right.set(title=f"average error at the end (dots: {RUNS} runs)", yticks=-np.arange(5), yticklabels=METHODS,
          xlabel="error")

print(f"mean of {RUNS} runs      final error   forgetting   right after learning")
for name in METHODS:
    last, right_after = E[name][-1], np.stack([E[name][k, :, k] for k in range(TASKS)], -1)
    print(f"  {name:<16}{final[name].mean():>13.2f}{(last - right_after)[:, :-1].mean():>13.2f}"
          f"{right_after.mean():>18.2f}")
plt.show()
