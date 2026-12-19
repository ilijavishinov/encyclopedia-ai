"""Snapshot ensembles & stochastic weight averaging (SWA).

Trains small networks with three learning-rate schedules and the same budget, then compares
averaging the predictions of checkpoints with averaging their weights.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PEAK_RATE = 0.3
CYCLES = 5            # number of snapshots (at least 3)
LANDSCAPE = "test"    # loss shown on the maps: "test" or "training"
SEED = 1
RUNS = 24             # complete training runs (different data and start) that are averaged
SHOW_RUN = 3          # run drawn on the maps

STEPS, BATCH, HIDDEN, KEEP = 3000, 10, 20, 10     # the weights are stored every KEEP steps
MOMENTUM, WEIGHT_DECAY = 0.9, 1e-3
rng = np.random.default_rng(SEED)
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
CENTRES = np.array([(-0.9, 0.5), (-0.2, -0.7), (0.8, 0.55), (-0.75, -0.35), (0.25, 0.4), (0.85, -0.45)])


def islands(n):
    """Six clouds of points with alternating classes."""
    k = np.arange(n) % 6
    return CENTRES[k] + rng.normal(0, 0.24, (n, 2)), (k >= 3).astype(float)


# --- the learning-rate schedules, as a fraction of the peak ------------------
def decay(s):
    return np.interp(s / STEPS, [0.5, 0.9], [1, 0.01])


def constant_end(s):
    return np.interp(s / STEPS, [0.5, 0.75], [1, 0.5])


def cyclic(s):
    length = STEPS / CYCLES
    return (np.cos(np.pi * (s % length) / length) + 1) / 2


# --- a 2 - H - H - 1 network; all weights live in one flat vector -----------------
SHAPES = [(HIDDEN, 2), (HIDDEN, 1), (HIDDEN, HIDDEN), (HIDDEN, 1), (1, HIDDEN), (1, 1)]
START_SD = [4, 4, 1.2 / HIDDEN**0.5, 0.3, 1 / HIDDEN**0.5, 0]
CUTS = np.cumsum([a * b for a, b in SHAPES])[:-1]


def unpack(w):
    return [part.reshape(*w.shape[:-1], *s) for part, s in zip(np.split(w, CUTS, axis=-1), SHAPES)]


def forward(w, x):
    W1, b1, W2, b2, W3, b3 = unpack(w)
    a = np.tanh(W1 @ x + b1)
    b = np.tanh(W2 @ a + b2)
    return a, b, W3 @ b + b3


def train(schedule, start, X, y):
    """SGD with momentum, all runs side by side. Returns stored weights: (time, run, weight)."""
    w, velocity, path = start.copy(), np.zeros_like(start), [start.copy()]
    for s in range(STEPS):
        rows = rng.integers(0, X.shape[1], (RUNS, BATCH))
        x = np.take_along_axis(X, rows[..., None], axis=1).transpose(0, 2, 1)
        a, b, logit = forward(w, x)
        W = unpack(w)
        d3 = (sigmoid(logit) - np.take_along_axis(y, rows, axis=1)[:, None]) / BATCH
        d2 = (W[4].transpose(0, 2, 1) @ d3) * (1 - b**2)
        d1 = (W[2].transpose(0, 2, 1) @ d2) * (1 - a**2)
        grads = [g for d, inputs in [(d1, x), (d2, a), (d3, b)]
                 for g in (d @ inputs.transpose(0, 2, 1), d.sum(axis=2))]
        gradient = np.concatenate([g.reshape(RUNS, -1) for g in grads], axis=1)
        velocity = MOMENTUM * velocity + gradient + WEIGHT_DECAY * w
        w = w - PEAK_RATE * schedule(s) * velocity
        if (s + 1) % KEEP == 0:
            path.append(w)
    return np.array(path)


def predict(w, X):
    return sigmoid(forward(w, X.T)[2][..., 0, :])


def log_loss(p, y):
    return -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1)).mean(axis=-1)


# --- train and combine ------------------------------------------------------
data = [islands(90) for _ in range(RUNS)]
X, y = np.array([d[0] for d in data]), np.array([d[1] for d in data])
X_test, y_test = islands(600)
start = np.concatenate([rng.normal(0, 1, (RUNS, a * b)) * sd for (a, b), sd in zip(SHAPES, START_SD)], axis=1)
paths = {f.__name__: train(f, start, X, y) for f in (decay, constant_end, cyclic)}

snapshot_steps = np.round(np.arange(1, CYCLES + 1) * STEPS / CYCLES / KEEP).astype(int)
snapshots = paths["cyclic"][snapshot_steps]                      # (snapshot, run, weight)
tail = paths["constant_end"][int(0.75 * STEPS / KEEP) + 1:]      # the last quarter of training
test_loss = lambda w: log_loss(predict(w, X_test), y_test)
results = {
    "standard decay, last weights": test_loss(paths["decay"][-1]),
    "constant rate, last weights": test_loss(tail[-1]),
    "SWA: averaged weights": test_loss(tail.mean(axis=0)),
    "cyclic rate, last snapshot": test_loss(snapshots[-1]),
    "snapshots: averaged predictions": log_loss(predict(snapshots, X_test).mean(axis=0), y_test),
    "snapshots: averaged weights": test_loss(snapshots.mean(axis=0)),
}
mean = {name: loss.mean() for name, loss in results.items()}


def draw_slice(a, centre, points, path, labels):
    """Loss on the plane through `centre` and `points`, with the path of SGD projected onto it."""
    u = points[0] - centre
    u /= np.linalg.norm(u)
    v = points[1] - centre
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    flat = lambda w: np.array([(w - centre) @ u, (w - centre) @ v])
    r = 1.6 * abs(flat(points)).max()
    g = np.linspace(-r, r, 45)
    plane = centre + g[None, :, None] * u + g[:, None, None] * v
    inputs, targets = (X_test, y_test) if LANDSCAPE == "test" else (X[SHOW_RUN], y[SHOW_RUN])
    loss = np.log(log_loss(predict(plane, inputs), targets))
    levels = loss.min() + np.linspace(0, 2.6, 14)
    a.contourf(g, g, loss, levels=levels, cmap="Blues", alpha=0.8, extend="both")
    a.plot(*flat(path), "C1", lw=0.8)
    a.plot(*flat(points), "C6o" if labels else "C1o", ms=8)
    for p, text in zip(flat(points).T, labels):
        a.annotate(text, p, xytext=(8, 5), textcoords="offset points", fontsize=8.5)
    a.plot(0, 0, "C7X" if labels else "kX", ms=12, label="average of the weights")
    a.set(xlim=(-r, r), ylim=(-r, r), xticks=[], yticks=[])
    a.grid(False)
    a.legend(loc="lower right")


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.5), height_ratios=[1, 1.4], layout="constrained")
t = np.arange(STEPS)
for f, color in [(decay, "0.6"), (constant_end, "C0"), (cyclic, "C6")]:
    ax[0, 0].plot(t, PEAK_RATE * np.array([f(s) for s in t]), color=color, label=f.__name__.replace("_", " "))
ax[0, 0].set(title="three schedules, same budget", xlabel="training step", ylabel="learning rate",
             ylim=(0, 1.35 * PEAK_RATE))
ax[0, 0].legend(ncols=3, loc="upper right")
bars = ax[0, 1].barh(list(mean), mean.values(), color=["0.7", "0.7", "C0", "0.7", "C6", "C7"])
ax[0, 1].bar_label(bars, fmt="%.3f", padding=3)
ax[0, 1].set(title=f"log loss on test data, average of {RUNS} runs", xlim=(0, 1.15 * max(mean.values())))
ax[0, 1].invert_yaxis()
last = snapshots[-3:, SHOW_RUN]
draw_slice(ax[1, 0], last.mean(axis=0), last, paths["cyclic"][snapshot_steps[-3]:, SHOW_RUN],
           [f"snapshot {CYCLES - 2 + i}" for i in range(3)])
ax[1, 0].set_title("cyclic rate: slice through the last three snapshots")
tail = tail[:, SHOW_RUN]
draw_slice(ax[1, 1], tail.mean(axis=0), tail[[24, -1]], tail, [])
ax[1, 1].set_title("constant rate: SGD circles, SWA sits in the middle")

standard = mean["standard decay, last weights"]
for name, loss in mean.items():
    print(f"{name:<33}{loss:.3f}  ({loss / standard - 1:+.0%})")
plt.show()
