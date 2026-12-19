"""Mean shift: clustering by climbing the density landscape.

A seed starts at every data point and walks to the weighted average of the points around
it, again and again. Seeds that end on the same peak (mode) form a cluster.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BANDWIDTH = 0.22     # width h of the Gaussian window, 0.05 to 0.8
N = 220              # number of points
STEPS = 60
SEED = 1


def make_data(rng):
    """Five groups with different shapes: centre x, y and width x, y."""
    groups = np.array([[-0.7, 0.5, 0.15, 0.15], [0.6, 0.55, 0.2, 0.12], [0.1, -0.1, 0.12, 0.12],
                       [-0.5, -0.6, 0.25, 0.12], [0.7, -0.6, 0.1, 0.18]])[np.arange(N) % 5]
    return rng.normal(groups[:, :2], groups[:, 2:])


def kernel(A, X, h):
    """Gaussian weight of every data point (columns) as seen from every position in A (rows)."""
    return np.exp(-((A[:, None] - X) ** 2).sum(-1) / (2 * h**2))


def mean_shift(X, h, steps):
    """Positions of all seeds after 0, 1, 2, ... steps: array (steps + 1, points, 2)."""
    path = [X]
    for _ in range(steps):
        K = kernel(path[-1], X, h)
        path.append(K @ X / K.sum(1, keepdims=True))      # move to the weighted mean of the data
    return np.array(path)


def find_modes(seeds, h):
    """Seeds closer than h / 2 to an already known mode belong to it, others start a new one."""
    modes, labels = [], []
    for s in seeds:
        near = [j for j, m in enumerate(modes) if np.linalg.norm(m - s) < h / 2]
        if not near:
            modes.append(s)
            near = [len(modes) - 1]
        labels.append(near[0])
    return np.array(modes), np.array(labels)


# --- compute ------------------------------------------------------------
X = make_data(np.random.default_rng(SEED))
path = mean_shift(X, BANDWIDTH, STEPS)
step_size = np.linalg.norm(np.diff(path, axis=0), axis=-1).mean(1)
bandwidths = np.arange(0.06, 0.81, 0.02)
modes_at = [len(find_modes(mean_shift(X, h, STEPS)[-1], h)[0]) for h in bandwidths]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["early", "end"], ["step", "sweep"]], figsize=(10, 7.6),
                             height_ratios=[1.7, 1], layout="constrained")
gx, gy = np.linspace(-1.4, 1.4, 120), np.linspace(-1.2, 1.2, 100)
grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
density = kernel(grid, X, BANDWIDTH).sum(1).reshape(100, 120)
for name, t in [("early", min(4, STEPS)), ("end", STEPS)]:
    modes, labels = find_modes(path[t], BANDWIDTH)
    colours = np.array([f"C{j % 8}" for j in labels])
    ax[name].contourf(gx, gy, density, 14, cmap="Blues", alpha=0.5)
    for i in range(N):
        ax[name].plot(*path[:t + 1, i].T, color=colours[i], lw=0.8, alpha=0.5)
    ax[name].scatter(*X.T, s=9, color=colours)
    ax[name].scatter(*modes.T, marker="x", s=70, color="k", lw=2, zorder=3)
    ax[name].set(title=f"after {t} steps: {len(modes)} modes (×)", aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.2, 1.2))
    ax[name].grid(False)
ax["step"].semilogy(np.arange(1, STEPS + 1), np.maximum(step_size, 1e-12))
ax["step"].set(title="mean step size of the seeds", xlabel="step")
ax["sweep"].plot(bandwidths, modes_at, "o-", ms=3.5)
ax["sweep"].axvline(BANDWIDTH, color="C1", ls="--", label=f"h = {BANDWIDTH}")
ax["sweep"].set(title=f"clusters after {STEPS} steps", xlabel="bandwidth h", ylabel="modes", yscale="log",
                yticks=[1, 2, 5, 10, 20, 50], yticklabels=[1, 2, 5, 10, 20, 50])
ax["sweep"].minorticks_off()
ax["sweep"].legend()

for t in (min(4, STEPS), STEPS):
    print(f"after {t:>2} steps  {len(find_modes(path[t], BANDWIDTH)[0])} modes, mean step size {step_size[t - 1]:.4f}")
print("cluster sizes   " + " · ".join(str(n) for n in np.bincount(labels)))
print("modes for h =   " + ", ".join(f"{h:.2f}: {m}" for h, m in zip(bandwidths[::4], modes_at[::4])))
plt.show()
