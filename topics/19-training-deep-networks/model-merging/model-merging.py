"""Model merging: average, task arithmetic and TIES.

Pretrains a small network on a curve, fine-tunes one copy per task (each task adds a bump
in its own section), and then merges the copies by arithmetic on their weights alone.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "task arithmetic"   # average, task arithmetic or TIES: shown in the top panel
TASKS = 3                    # number of tasks merged in the top panel, 1 to 8
STRENGTH = 1.0               # lambda, for task arithmetic and TIES (-1: unlearn)
KEEP = 0.2                   # TIES: fraction of the changes that survives trimming
SPECIALISTS = "same start"   # same start, old data mixed in or separate starts
WORLDS = 5                   # sets of tasks averaged in the lower right panel
SEED = 1

SECTIONS, WIDTH, H, K = 8, 0.25, 64, 12
METHODS = ["average", "task arithmetic", "TIES"]
SHAPES = [(1, H), (1, H), (H, K), (1, K), (K, 1), (1, 1)]
SPLITS = np.cumsum([a * b for a, b in SHAPES])[:-1]
grid = np.linspace(-1, 1, 161)


def unpack(w):
    """All weights live in one vector, so that merging is plain vector arithmetic."""
    return [piece.reshape(shape) for piece, shape in zip(np.split(w, SPLITS), SHAPES)]


def network(w, x):
    """x -> 64 bell-shaped units -> 12 tanh units -> 1 output."""
    slope, shift, W, b, v, c = unpack(w)
    z = x[:, None] * slope + shift
    h1 = np.exp(-z**2)
    h2 = np.tanh(h1 @ W + b)
    return (h2 @ v + c)[:, 0], z, h1, h2


def random_start(rng):
    slope = 12 * rng.uniform(0.7, 1.3, H)
    shift = -slope * (-1.1 + 2.2 * (np.arange(H) + rng.random(H)) / H)
    return np.concatenate([slope, shift, rng.normal(0, 0.3, H * K + K), rng.normal(0, K**-0.5, K), [0]])


def fit(w, x, y, steps, rate):
    """Full-batch Adam with a falling learning rate."""
    w, m, s = w.copy(), np.zeros_like(w), np.zeros_like(w)
    for t in range(1, steps + 1):
        out, z, h1, h2 = network(w, x)
        W, v = unpack(w)[2], unpack(w)[4]
        e3 = (2 * (out - y) / len(x))[:, None]
        e2 = e3 @ v.T * (1 - h2**2)
        e1 = e2 @ W.T * -2 * h1 * z
        g = np.concatenate([x @ e1, e1.sum(0), (h1.T @ e2).ravel(), e2.sum(0), (h2.T @ e3).ravel(),
                            e3.sum(0)])
        m += 0.1 * (g - m)
        s += 0.001 * (g**2 - s)
        step = rate * (1 - (t - 1) / steps) * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        w -= step * m / (np.sqrt(s) + 1e-3)
    return w


def make_world(seed):
    """Pretrained weights, one fine-tuned copy per section, and the curves."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 0.4, (2, 3, 1))
    freq = 2 * np.arange(1, 4)[:, None]
    left = -1 + WIDTH * rng.permutation(SECTIONS)                       # task t lives in [left, left + WIDTH]
    sign = rng.choice([-1, 1], SECTIONS)

    def old(x):
        return np.sum(a * np.sin(freq * x) + b * np.cos(freq * x), axis=0)

    def bump(t, x):
        inside = (x >= left[t]) & (x <= left[t] + WIDTH)
        return inside * sign[t] * 0.9 * np.sin(np.pi * (x - left[t]) / WIDTH)**2

    def pretrain():
        x = np.linspace(-1, 1, 40)
        return fit(random_start(rng), x, old(x), 600, 0.02)

    base, copies = pretrain(), []
    for t in range(SECTIONS):
        x = np.linspace(left[t], left[t] + WIDTH, 12)
        if SPECIALISTS == "old data mixed in":
            extra = np.linspace(-1, 1, 14)
            x = np.r_[x, extra[(extra < left[t] - 0.02) | (extra > left[t] + WIDTH + 0.02)]]
        start = pretrain() if SPECIALISTS == "separate starts" else base
        copies.append(fit(start, x, old(x) + bump(t, x), 100, 0.01))
    return dict(base=base, changes=np.array(copies) - base, left=left, old=old, bump=bump)


def merge(world, method, tasks, strength, keep=KEEP):
    """Only arithmetic on the weights; no training."""
    tau = world["changes"][:tasks]                                       # (tasks, weights)
    if method == "average":
        return world["base"] + tau.mean(axis=0)
    if method == "task arithmetic":
        return world["base"] + strength * tau.sum(axis=0)
    cut = np.quantile(np.abs(tau), 1 - keep, axis=1, keepdims=True)      # TIES: trim small changes,
    tau = np.where(np.abs(tau) >= cut, tau, 0)
    agree = tau * np.sign(tau.sum(axis=0)) > 0                           # vote on the sign of every weight
                                                                         # and average the changes that agree
    return world["base"] + strength * np.sum(tau * agree, axis=0) / np.maximum(agree.sum(axis=0), 1)


def error(world, w, tasks):
    """Mean squared error on the sections of the first tasks."""
    errors = []
    for t in range(tasks):
        x = np.linspace(world["left"][t], world["left"][t] + WIDTH, 11)
        errors.append(np.mean((network(w, x)[0] - world["old"](x) - world["bump"](t, x))**2))
    return np.mean(errors)


# --- compute ------------------------------------------------------------
worlds = [make_world(SEED + i) for i in range(WORLDS)]
counts = np.arange(1, SECTIONS + 1)
errors = {m: np.array([[error(w, merge(w, m, n, STRENGTH), n) for n in counts] for w in worlds])
          for m in METHODS}
untouched = np.array([[error(w, w["base"], n) for n in counts] for w in worlds])

world = worlds[0]
axis = np.linspace(-0.5, 1.6, 25)                                        # mix the first two changes freely
one, two = world["changes"][:2]
pair = np.array([[error(world, world["base"] + a * one + b * two, 2) for a in axis] for b in axis])

# --- draw ---------------------------------------------------------------
colors = dict(zip(METHODS, ["C1", "C0", "C2"]))
fig, axes = plt.subplot_mosaic([["curve", "curve"], ["map", "count"]], figsize=(9, 7.5), layout="constrained")
ax = axes["curve"]
for t in range(TASKS):
    ax.axvspan(world["left"][t], world["left"][t] + WIDTH, color="C3", alpha=0.12, lw=0)
ax.plot(grid, network(world["base"], grid)[0], color="0.6", label="pretrained network")
goal = world["old"](grid) + sum(world["bump"](t, grid) for t in range(TASKS))
ax.plot(grid, goal, "k--", lw=1.2, label="goal")
merged = merge(world, METHOD, TASKS, STRENGTH)
ax.plot(grid, network(merged, grid)[0], color=colors[METHOD], lw=2.5, label="merged network")
ax.set(title=f"{METHOD}, {TASKS} tasks (shaded)", xlabel="x")
ax.legend()
image = axes["map"].imshow(np.log10(pair), origin="lower", extent=[axis[0], axis[-1]] * 2,
                           cmap="Blues_r", aspect="auto")
for x, y, name in [(0, 0, "pretrained"), (1, 0, "model 1"), (0, 1, "model 2"), (0.5, 0.5, "average"),
                   (1, 1, "sum")]:
    axes["map"].plot(x, y, "o", color="C1", mec="w")
    axes["map"].annotate(name, (x, y), (0, 7), textcoords="offset points", ha="center",
                         bbox=dict(fc="w", ec="none", alpha=0.7, pad=1))
axes["map"].set(title="tasks 1 and 2", xlabel="times change 1", ylabel="times change 2")
axes["map"].grid(False)
fig.colorbar(image, ax=axes["map"], label="log10 of the error")
for m in METHODS:
    axes["count"].semilogy(counts, errors[m].mean(axis=0), "o-", color=colors[m], label=m)
axes["count"].semilogy(counts, untouched.mean(axis=0), color="0.6", label="no merge")
axes["count"].set(title=f"average of {WORLDS} sets of tasks", xlabel="tasks merged",
                  ylabel="error on these tasks")
axes["count"].legend()

print(f"specialists: {SPECIALISTS}; strength {STRENGTH}; TIES keeps {KEEP:.0%}")
print(f"first set, {TASKS} tasks: pretrained {untouched[0, TASKS - 1]:.3f}, "
      + ", ".join(f"{m} {errors[m][0, TASKS - 1]:.3f}" for m in METHODS))
print("tasks merged       " + "".join(f"{n:>8}" for n in counts))
for m in METHODS:
    print(f"{m:<19}" + "".join(f"{v:>8.3f}" for v in errors[m].mean(axis=0)))
plt.show()
