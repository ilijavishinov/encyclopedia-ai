"""Energy-based model: dig valleys at the data, fill them where the model's own samples gather.

A small network gives every point of the plane an energy. The negative samples come from
Langevin dynamics. In two dimensions a grid gives the partition function, so the distance
to the true density can be computed exactly.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "moons"         # "moons", "spots" or "circles"
START = "buffer"       # where negatives start: "buffer" (their last position), "noise" or "data"
LANGEVIN = 10          # Langevin steps per training step
RULE = "right"         # added after training: "none", "right", "hole" or "line"
STEPS = 500
SEED = 1

HIDDEN, BATCH, BUFFER, RATE = 32, 64, 600, 0.008
STEP_SIZE, MAX_SLOPE = 0.08, 40             # Langevin step; steeper slopes are cut to keep it stable
RANGE, CELLS = 1.5, 48
rng = np.random.default_rng(SEED)

# --- data: many small round bells along a shape, so the density is known ---------
arc = np.linspace(0, np.pi, 30)
ring = lambda n, r: r * np.column_stack([np.cos(np.arange(n) / n * 2 * np.pi), np.sin(np.arange(n) / n * 2 * np.pi)])
moon = np.column_stack([0.7 * np.cos(arc) - 0.33, 0.8 * np.sin(arc) - 0.22])
centres, width = {"moons": (np.vstack([moon, -moon]), 0.09), "spots": (ring(8, 0.85), 0.12),
                  "circles": (np.vstack([ring(64, 1.0), ring(32, 0.4)]), 0.08)}[DATA]


def real(n):
    return centres[rng.integers(len(centres), size=n)] + width * rng.normal(size=(n, 2))


def noise(n):
    return rng.uniform(-RANGE, RANGE, (n, 2))


axis = (np.arange(CELLS) + 0.5) / CELLS * 2 * RANGE - RANGE
grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
true = np.exp(-((grid[:, None] - centres) ** 2).sum(-1) / (2 * width ** 2)).sum(1)
true /= true.sum()

# --- the energy: a network 2 -> 32 -> 32 -> 1 plus a weak fixed bowl -------------
W = [4 * rng.normal(size=(2, HIDDEN)), 2 * rng.normal(size=(1, HIDDEN)),
     rng.normal(size=(HIDDEN, HIDDEN)) / np.sqrt(HIDDEN), np.zeros((1, HIDDEN)),
     0.5 * rng.normal(size=(HIDDEN, 1)) / np.sqrt(HIDDEN)]


def silu(v):
    s = 1 / (1 + np.exp(-v))
    return v * s, s + v * s * (1 - s)                              # value and slope


def energy(x):
    """Energy of each point, its slope at the point, and what is needed for the weight gradient."""
    a1, d1 = silu(x @ W[0] + W[1])
    a2, d2 = silu(a1 @ W[2] + W[3])
    g2 = W[4].T * d2
    g1 = g2 @ W[2].T * d1
    return (a2 @ W[4])[:, 0] + (x ** 2).sum(1) / 2, g1 @ W[0].T + x, (x, a1, a2, g1, g2)


def weight_gradient(parts, s):
    """Sum over the points of s times the derivative of the energy with respect to the weights."""
    x, a1, a2, g1, g2 = parts
    s = s[:, None]
    return [x.T @ (s * g1), (s * g1).sum(0, keepdims=True), a1.T @ (s * g2), (s * g2).sum(0, keepdims=True),
            (s * a2).sum(0)[:, None]]


def rule(x, name):
    """A hand-written energy and its slope."""
    if name == "right":
        s = 1 / (1 + np.exp(12 * x[:, 0]))
        return np.logaddexp(0, -12 * x[:, 0]), np.column_stack([-12 * s, 0 * s])
    if name == "hole":
        e = 8 * np.exp(-((x - [0.7, -0.6]) ** 2).sum(1) / 0.25)
        return e, -2 * (x - [0.7, -0.6]) * e[:, None] / 0.25
    strength = 12 if name == "line" else 0
    return strength * x[:, 1] ** 2, 2 * strength * x * [0, 1]


def langevin(x, steps, extra="none"):
    for _ in range(steps):
        slope = energy(x)[1] + rule(x, extra)[1]
        slope *= np.minimum(1, MAX_SLOPE / (np.linalg.norm(slope, axis=1, keepdims=True) + 1e-9))
        x = x - STEP_SIZE ** 2 / 2 * slope + STEP_SIZE * rng.normal(size=x.shape)
    return x


def density(extra="none"):
    e = energy(grid)[0] + rule(grid, extra)[0]
    p = np.exp(e.min() - e)
    return e - e.min(), p / p.sum()


def distance():
    p = density()[1]
    return np.sum(true * np.log(np.maximum(true, 1e-300) / np.maximum(p, 1e-300)))


def on_data(x):
    return (np.linalg.norm(x[:, None] - centres, axis=2).min(1) < 3 * width).mean()


# --- train ----------------------------------------------------------------
buffer, curve = noise(BUFFER), [(0, distance())]
m, v = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
for step in range(1, STEPS + 1):
    chosen = rng.choice(BUFFER, BATCH, replace=False)
    if START == "buffer":
        start = np.where(rng.random((BATCH, 1)) < 0.05, noise(BATCH), buffer[chosen])
    else:
        start = real(BATCH) if START == "data" else noise(BATCH)
    negatives = buffer[chosen] = langevin(start, LANGEVIN)
    up, _, parts_up = energy(negatives)
    down, _, parts_down = energy(real(BATCH))
    dig = weight_gradient(parts_down, (1 + 0.02 * down) / BATCH)   # 0.02: keeps the energies small
    fill = weight_gradient(parts_up, (-1 + 0.02 * up) / BATCH)
    rate = RATE * min(1, 1 - 0.9 * (step / STEPS - 0.5) / 0.5)
    for k, g in enumerate(a + b for a, b in zip(dig, fill)):      # Adam
        m[k], v[k] = 0.5 * m[k] + 0.5 * g, 0.99 * v[k] + 0.01 * g * g
        W[k] -= rate * m[k] / (1 - 0.5 ** step) / (np.sqrt(v[k] / (1 - 0.99 ** step)) + 1e-8)
    if step % 10 == 0:
        curve.append((step, distance()))
curve = np.array(curve)

# --- draw ---------------------------------------------------------------
chains = langevin(noise(300), 150, RULE)
(e, p), (_, with_rule) = density(), density(RULE)
fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
box = dict(extent=(-RANGE, RANGE, -RANGE, RANGE), origin="lower", cmap="Blues")
panels = [(np.maximum(0, 8 - e), "energy (dark = low)\nand negatives", buffer[:300]), (p ** 0.5, "density it implies", None),
          (true ** 0.5, "true density", None), (with_rule ** 0.5, f'density with rule "{RULE}"\nand new samples', chains)]
for ax, (values, title, points) in zip(axes.flat, panels):
    ax.imshow(values.reshape(CELLS, CELLS), **box)
    if points is not None:
        ax.plot(*points.T, ".", ms=3, color="C1")
    ax.set(title=title, xlim=(-RANGE, RANGE), ylim=(-RANGE, RANGE), xticks=[], yticks=[])
    ax.grid(False)
middle = slice(CELLS // 2 * CELLS, (CELLS // 2 + 1) * CELLS)
axes[1, 1].plot(axis, e[middle], label="learned")
axes[1, 1].plot(axis, -np.log(np.maximum(true[middle] / true.max(), 1e-9)), color="C2", lw=4, alpha=0.4, label="true")
axes[1, 1].set(title="energy along the middle", ylim=(0, 12), xlabel="position")
axes[1, 1].legend()
axes[1, 2].plot(*curve.T, color="C4")
axes[1, 2].set(title="distance to the truth (KL)", xlabel="training step", ylim=(0, 1.1 * min(6, curve[:, 1].max())))

print(f"{DATA}, negatives start at {START}, {LANGEVIN} Langevin steps, {STEPS} training steps")
print(f"distance to the truth (KL): {curve[0, 1]:.2f} before, {curve[-1, 1]:.2f} after training")
print(f"negatives that lie on the data: {on_data(buffer):.0%}")
print(f"fresh samples with rule {RULE}: {(chains[:, 0] > 0).mean():.0%} in the right half, {on_data(chains):.0%} on the data")
plt.show()
