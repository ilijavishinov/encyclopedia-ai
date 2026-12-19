"""Self-organizing map (Kohonen).

Trains a square grid of units on 2-D data: the unit nearest to a random sample is pulled
towards it and drags its grid neighbours along, less and less as training goes on.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "square"    # square, ring, blobs, s-curve
GRID = 10             # the map has GRID x GRID units
SCHEDULE = "normal"   # normal (3000 steps), fast (300 steps, radius shrinks in 30)
SEED = 1


def make_data(rng, n=600):
    if DATASET == "square":
        return rng.uniform(-1, 1, (n, 2))
    if DATASET == "ring":
        angle, radius = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.6, 0.9, n)
        return np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    if DATASET == "blobs":
        side = np.where(rng.random(n) < 0.5, -1, 1)
        return np.c_[0.5 * side, -0.3 * side] + rng.normal(0, 0.18, (n, 2))
    t = rng.uniform(-1.5, 1.5, n) * np.pi
    return np.c_[0.8 * np.sin(t), 0.4 * np.sign(t) * (np.cos(t) - 1)] + rng.normal(0, 0.05, (n, 2))


def schedule(progress):
    """Learning rate and neighbourhood radius. Both shrink exponentially; progress goes from 0 to 1."""
    rate = 0.5 * (0.02 / 0.5) ** progress
    start = GRID / 2
    speed = 10 if SCHEDULE == "fast" else 1
    return rate, start * (0.5 / start) ** min(1, speed * progress)


def train(X, steps, rng):
    """Weights of all units after every step: array (steps + 1, units, 2)."""
    place = np.stack(np.meshgrid(np.arange(GRID), np.arange(GRID)), -1).reshape(-1, 2)   # position on the grid
    W = rng.normal(0, 0.05, (GRID**2, 2))                          # position in data space: a small tangle
    history = [W]
    for t in range(steps):
        rate, radius = schedule(t / steps)
        x = X[rng.integers(len(X))]
        winner = ((W - x) ** 2).sum(1).argmin()
        grid_distance2 = ((place - place[winner]) ** 2).sum(1)
        pull = rate * np.exp(-grid_distance2 / (2 * radius**2))    # strongest for the winner itself
        W = W + pull[:, None] * (x - W)
        history.append(W)
    return np.array(history)


def quantisation_error(X, W):
    """Mean distance from a data point to its nearest unit."""
    return np.linalg.norm(X[:200, None] - W, axis=-1).min(1).mean()


def u_matrix(W):
    """Mean distance in data space from each unit to its 2-4 neighbours on the grid."""
    M = W.reshape(GRID, GRID, 2)
    total, count = np.zeros((GRID, GRID)), np.zeros((GRID, GRID))
    across, down = np.linalg.norm(np.diff(M, axis=1), axis=-1), np.linalg.norm(np.diff(M, axis=0), axis=-1)
    for part, gap in [(np.s_[:, :-1], across), (np.s_[:, 1:], across), (np.s_[:-1], down), (np.s_[1:], down)]:
        total[part] += gap
        count[part] += 1
    return total / count


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = make_data(rng)
steps = 300 if SCHEDULE == "fast" else 3000
history = train(X, steps, rng)
snapshots = [0, steps // 30, steps // 4, steps]

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), layout="constrained")
for ax, t in zip(axes.flat, snapshots):
    net = history[t].reshape(GRID, GRID, 2)
    ax.scatter(*X.T, s=5, color="0.75")
    ax.plot(net[..., 0], net[..., 1], color="C0", lw=1.2)          # columns of the grid ...
    ax.plot(net[..., 0].T, net[..., 1].T, color="C0", lw=1.2)      # ... and rows
    ax.scatter(*history[t].T, s=12, color="C1", zorder=3)
    ax.set(title=f"step {t}: radius σ = {schedule(t / steps)[1]:.2f}", aspect="equal", xlim=(-1.15, 1.15),
           ylim=(-1.1, 1.1))
    ax.grid(False)
image = axes[1, 1].imshow(u_matrix(history[-1]), origin="lower", vmin=0)
axes[1, 1].set(title="U-matrix: distance to grid neighbours", xticks=[], yticks=[])
axes[1, 1].grid(False)
fig.colorbar(image, ax=axes[1, 1], shrink=0.8)
every = np.unique(np.linspace(0, steps, 60).astype(int))
axes[1, 2].plot(every, [quantisation_error(X, history[t]) for t in every], label="quantisation error")
axes[1, 2].plot(every, [schedule(t / steps)[0] for t in every], color="0.6", label="learning rate η")
axes[1, 2].set(title="training", xlabel="step", ylim=(0, None))
axes[1, 2].legend()

print(f"{GRID} x {GRID} units, {DATASET} data, {SCHEDULE} schedule")
for t in snapshots:
    rate, radius = schedule(t / steps)
    print(f"step {t:>4}  rate {rate:.3f}  radius {radius:.2f}  quantisation error {quantisation_error(X, history[t]):.3f}")
plt.show()
