"""Multi-task learning: one trunk, many heads.

Fits several noisy curves with a few examples each, once with one network whose lower
layers are shared by all tasks and once with a separate network per task. Sharing helps
when the curves are related and hurts when they are not.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RELATEDNESS = 1.0        # 0 (every curve has its own shape) to 1 (mixtures of two shapes)
TASKS = 12               # 2 to 12
EXAMPLES = 7             # per task, 4 to 16
FEATURES = 4             # width of the trunk's output, 1 to 10
COMBINE = "plain sum"    # plain sum or gradient surgery
WORLDS = 4               # simulated worlds averaged in the lower left panel
SEED = 1

HIDDEN, STEPS, LEARNING_RATE = 24, 400, 0.02
grid = np.linspace(-1, 1, 41)


def random_shape(rng):
    """A smooth random curve with mean 0 and standard deviation 1."""
    a, b = rng.normal(size=(2, 3, 1))
    k = 3 * np.arange(1, 4)[:, None]

    def raw(x):
        return np.sum(a * np.sin(k * x) + b * np.cos(k * x), axis=0)
    mean, std = raw(grid).mean(), raw(grid).std()
    return lambda x: (raw(x) - mean) / std


def make_tasks(rng, relatedness):
    """Training points and the true curve of every task."""
    common = [random_shape(rng), random_shape(rng)]
    xs, ys, truth = [], [], []
    for _ in range(TASKS):
        angle, own = rng.uniform(0, 2 * np.pi), random_shape(rng)

        def curve(x):
            shared = np.cos(angle) * common[0](x) + np.sin(angle) * common[1](x)
            return np.sqrt(relatedness) * shared + np.sqrt(1 - relatedness) * own(x)
        x = -1 + 2 * (np.arange(EXAMPLES) + rng.random(EXAMPLES)) / EXAMPLES
        xs.append(x)
        ys.append(curve(x) + rng.normal(0, 0.1, EXAMPLES))
        truth.append(curve(grid))
    return np.array(xs), np.array(ys), np.array(truth)


def surgery(G):
    """PCGrad: remove from every task gradient the part that points against another task.

    G has one row per task.
    """
    P = G.copy()
    for i in range(len(G)):
        for s in range(1, len(G)):
            g = G[(i + s) % len(G)]
            P[i] -= min(0, P[i] @ g) / (g @ g + 1e-12) * g
    return P


def train(x, y, share, rng):
    """One head per task, on a shared trunk or on a trunk of its own. Returns the fitted curves."""
    trunks = 1 if share else TASKS
    W1, b1 = rng.normal(0, 3, (trunks, 1, HIDDEN)), rng.normal(0, 1.8, (trunks, 1, HIDDEN))
    W2, b2 = rng.normal(0, HIDDEN**-0.5, (trunks, HIDDEN, FEATURES)), np.zeros((trunks, 1, FEATURES))
    head, bias = rng.normal(0, FEATURES**-0.5, (TASKS, FEATURES, 1)), np.zeros((TASKS, 1, 1))
    params = [W1, b1, W2, b2, head, bias]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]

    def forward(x):
        h1 = np.tanh(x[..., None] @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        return h1, h2, h2 @ head + bias

    conflicts = []
    for t in range(1, STEPS + 1):
        h1, h2, out = forward(x)
        e3 = 2 * (out - y[..., None]) / EXAMPLES
        e2 = e3 @ head.swapaxes(1, 2) * (1 - h2**2)
        e1 = e2 @ W2.swapaxes(1, 2) * (1 - h1**2)
        grads = [x[:, None] @ e1, e1.sum(1, keepdims=True), h1.swapaxes(1, 2) @ e2, e2.sum(1, keepdims=True),
                 h2.swapaxes(1, 2) @ e3, e3.sum(1, keepdims=True)]
        if share:                          # the trunk gets the sum of all task gradients
            flat = np.concatenate([g.reshape(TASKS, -1) for g in grads[:4]], axis=1)
            if t % 40 == 0:
                conflicts.append(np.mean((flat @ flat.T)[~np.eye(TASKS, dtype=bool)] < 0))
            total = (surgery(flat) if COMBINE == "gradient surgery" else flat).sum(0)
            pieces = np.split(total, np.cumsum([p.size for p in params[:3]]))
            grads[:4] = [piece.reshape(p.shape) for piece, p in zip(pieces, params)]
        rate = LEARNING_RATE * (1 - (t - 1) / STEPS)
        for p, g, mi, vi in zip(params, grads, m, v):
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= rate * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)
    return forward(np.tile(grid, (TASKS, 1)))[2][..., 0], np.mean(conflicts) if share else 0


def compare(seed, relatedness):
    rng = np.random.default_rng(seed)
    x, y, truth = make_tasks(rng, relatedness)
    (shared, conflict), (separate, _) = train(x, y, True, rng), train(x, y, False, rng)
    errors = [np.mean((fit - truth)**2, axis=1) for fit in (shared, separate)]
    return x, y, truth, shared, separate, errors, conflict


# --- compute ------------------------------------------------------------
x, y, truth, shared, separate, errors, conflict = compare(SEED, RELATEDNESS)
levels = np.linspace(0, 1, 6)
sweep = np.array([np.mean([[e.mean() for e in compare(SEED + 1 + w, r)[5]] for w in range(WORLDS)], axis=0)
                  for r in levels])

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9.5, 8), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.7, 1])
axes = top.subplots(3, 4, sharex=True, sharey=True).ravel()
for t, ax in enumerate(axes):
    ax.set_visible(t < TASKS)
    if t < TASKS:
        ax.plot(grid, truth[t], "--", color="0.5", lw=1, label="truth")
        ax.plot(grid, separate[t], "C1", lw=1.5, label="separate network")
        ax.plot(grid, shared[t], "C0", lw=2, label="shared trunk")
        ax.plot(x[t], y[t], "k.", ms=6)
        ax.set(title=f"task {t + 1}", ylim=(-3, 3))
top.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
left, right = bottom.subplots(1, 2)
left.plot(levels, sweep[:, 0], "o-", label="shared trunk")
left.plot(levels, sweep[:, 1], "o-", label="separate networks")
left.set(title=f"average of {WORLDS} other worlds", xlabel="relatedness of the tasks", ylabel="test error",
         ylim=(0, None))
left.legend()
g = np.array([[1.6, 0.5], [-0.9, 1.1]])           # the idea of gradient surgery, for two tasks
for vectors, alpha in [(g, 1), (surgery(g), 0.4)]:
    for vector, color in zip([*vectors, vectors.mean(0)], ["C2", "C6", "k"]):
        right.annotate("", vector, (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, alpha=alpha, lw=2))
right.set(title="two task gradients and their mean\n(pale: after gradient surgery)", aspect="equal",
          xlim=(-1.4, 2), ylim=(-0.2, 1.4))

print(f"relatedness {RELATEDNESS}, {TASKS} tasks, {EXAMPLES} examples each, {COMBINE}")
print(f"test error: shared trunk {errors[0].mean():.3f}, separate networks {errors[1].mean():.3f}")
print(f"tasks helped by sharing: {(errors[0] < errors[1]).sum()} of {TASKS}; "
      f"conflicting gradient pairs: {conflict:.0%}")
print("relatedness   " + "".join(f"{r:6.1f}" for r in levels))
print("shared        " + "".join(f"{v:6.2f}" for v in sweep[:, 0]))
print("separate      " + "".join(f"{v:6.2f}" for v in sweep[:, 1]))
plt.show()
