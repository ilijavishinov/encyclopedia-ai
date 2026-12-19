"""Flow matching and rectified flow on 2-D data.

A small network learns the average velocity of straight lines from noise to data.
Following it turns noise into new samples; "reflow" then straightens the paths.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "blobs"     # blobs (eight on a ring), moons, two
SAMPLING_STEPS = 20   # Euler steps N from noise to data (1 to 40)
TIME = 0.5            # the moment at which the velocity field is drawn (0 to 1)
REFLOW_ROUNDS = 1     # retrain on (noise, own sample) pairs this many times (0 to 2)
STEPS = 4000          # training steps before the first reflow; each reflow adds 1500
BATCH = 64
LEARNING_RATE = 0.003
SEED = 0

rng = np.random.default_rng(SEED)


def make_data(n=800):
    i, noise = np.arange(n), rng.normal(size=(n, 2))
    if DATASET == "blobs":
        a = 2 * np.pi * i / 8
        return 2.2 * np.c_[np.cos(a), np.sin(a)] + 0.18 * noise
    if DATASET == "two":
        return np.c_[np.where(i % 2, 2, -2), np.zeros(n)] + 0.3 * noise
    t = np.pi * rng.random(n)
    x = np.where(i % 2, 1 - np.cos(t), np.cos(t)) - 0.5
    y = np.where(i % 2, 0.5 - np.sin(t), np.sin(t)) - 0.25
    return (0.85 * np.c_[x, y] + 0.05 * noise) * [2.4, 2.8]


# --- the velocity network v(x, t): 3 inputs, two layers of 64 tanh units, 2 outputs ------
params = []
for n_in, n_out in [(3, 64), (64, 64), (64, 2)]:
    params += [rng.normal(0, n_in**-0.5, (n_in, n_out)), np.zeros(n_out)]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
updates = 0


def velocity(x, t, keep=None):
    W1, b1, W2, b2, W3, b3 = params
    inputs = np.c_[x, np.broadcast_to(t, len(x))]
    h1 = np.tanh(inputs @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    if keep is not None:
        keep.extend([inputs, h1, h2])
    return h2 @ W3 + b3


def train_step(x0, x1):
    """One Adam step of conditional flow matching."""
    global updates
    t = rng.random((len(x0), 1))
    xt = (1 - t) * x0 + t * x1                       # a random point on the straight line from x0 to x1 ...
    layers = []
    error = velocity(xt, t[:, 0], layers) - (x1 - x0)                # ... should move with the line's velocity
    g, grads = 2 * error, []
    for i in (4, 2, 0):                              # backpropagation, last layer first
        grads = [layers[i // 2].T @ g / len(g), g.mean(0)] + grads
        if i > 0:
            g = g @ params[i].T * (1 - layers[i // 2] ** 2)
    updates += 1
    for p, grad, mi, vi in zip(params, grads, m, v):
        mi += 0.1 * (grad - mi)
        vi += 0.001 * (grad**2 - vi)
        p -= LEARNING_RATE * mi / (1 - 0.9**updates) / (np.sqrt(vi / (1 - 0.999**updates)) + 1e-8)
    return np.mean(np.sum(error**2, axis=1))


def follow(x, n):
    """Euler integration from t = 0 (noise) to t = 1 (data) in n steps. Returns the whole path."""
    path = [x]
    for k in range(n):
        path.append(path[-1] + velocity(path[-1], k / n) / n)
    return np.array(path)


# --- train, sample, reflow ----------------------------------------------
data = make_data()
noise = rng.normal(size=(500, 2))                    # the same starting points for every picture
g = np.stack(np.meshgrid(np.arange(-3, 3.1, 0.6), np.arange(-3, 3.1, 0.6)), -1).reshape(-1, 2)
counts = [1, 2, SAMPLING_STEPS]
losses, rounds = [], []
for r in range(REFLOW_ROUNDS + 1):
    if r == 0:                                       # independent noise and data: the lines cross
        for _ in range(STEPS):
            losses.append(train_step(rng.normal(size=(BATCH, 2)), data[rng.integers(0, len(data), BATCH)]))
    else:                                            # each noise point with the sample it produced
        start = rng.normal(size=(1500, 2))
        end = follow(start, 30)[-1]
        for _ in range(1500):
            pick = rng.integers(0, 1500, BATCH)
            losses.append(train_step(start[pick], end[pick]))
    rounds.append(([follow(noise, n) for n in counts], velocity(g, TIME)))

# --- draw ---------------------------------------------------------------
rows = REFLOW_ROUNDS + 1
fig = plt.figure(figsize=(11, 3.7 * rows + 2.2), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[3.7 * rows, 2.2])
axes = top.subplots(rows, 3, sharex=True, sharey=True, squeeze=False)
for r, (paths, field) in enumerate(rounds):
    for a, n, path in zip(axes[r], counts, paths):
        a.scatter(*data[:300].T, s=5, color="0.7", label="data")
        if n == counts[-1]:
            a.quiver(*g.T, *(0.12 * field).T, angles="xy", scale_units="xy", scale=1, color="C2", width=0.004,
                     label=f"velocity at t = {TIME}")
        a.plot(path[:, :24, 0], path[:, :24, 1], color="C0", lw=0.8, alpha=0.7, label=["paths from noise"] + [None] * 23)
        a.scatter(*path[-1].T, s=6, color="C1", zorder=3, label="samples")
        a.set(title=f"{'after training' if r == 0 else f'after reflow {r}'}: N = {n}", aspect="equal",
              xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
        a.grid(False)
top.legend(*axes[0, 2].get_legend_handles_labels(), loc="outside upper center", ncols=4, markerscale=2)
a = bottom.subplots()
blocks = np.array(losses)[:len(losses) // 50 * 50].reshape(-1, 50).mean(1)
a.plot(50 * np.arange(1, len(blocks) + 1), blocks)
for r in range(REFLOW_ROUNDS):
    a.axvline(STEPS + 1500 * r, color="k", ls="--", lw=1, label="reflow: new pairs" if r == 0 else None)
a.set(xlabel="training step", ylabel="squared error", title="flow-matching loss", ylim=(0, None))
if REFLOW_ROUNDS:
    a.legend(loc="upper right")

print(f"{DATASET}: {updates} training steps; distance = mean from a sample to the nearest data point")
for r, (paths, _) in enumerate(rounds):
    to_data = [np.linalg.norm(p[-1][:, None] - data[None, :400], axis=2).min(1).mean() for p in paths]
    print(f"{'after training' if r == 0 else f'after reflow {r}':<16}"
          + "   ".join(f"N = {n}: {d:.3f}" for n, d in zip(counts, to_data)))
    travelled = np.linalg.norm(np.diff(paths[-1], axis=0), axis=2).sum(0)
    straight = np.linalg.norm(paths[-1][-1] - paths[-1][0], axis=1)
    extra = np.mean(travelled / straight - 1)
    print(f"{'':<16}paths are on average {extra:.1%} longer than straight lines (N = {counts[-1]})")
plt.show()
