"""Neural ODE: a network that is a velocity field.

Trains a small network f(h, t) so that points carried along dh/dt = f(h, t)
from t = 0 to t = 1 end up on two sides of a straight line. Gradients are
computed by backpropagating through the steps of the ODE solver.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "circles"   # circles (a disk inside a ring), moons
AUGMENT = False       # add one extra dimension to the state, starting at 0
SOLVER = "rk4"        # rk4 (4 evaluations of f per step), euler (= residual blocks)
SOLVER_STEPS = 10     # steps from t = 0 to t = 1, 1 to 20
TRAIN_STEPS = 1500
SEED = 1
HIDDEN, LEARNING_RATE = 24, 0.02

# Every evaluation of f inside one step of size dt starts at h + offset * dt * (previous evaluation);
# the step itself is the weighted average of all of them.
OFFSETS, WEIGHTS = {"euler": ([0], [1]), "rk4": ([0, 1 / 2, 1 / 2, 1], [1 / 6, 1 / 3, 1 / 3, 1 / 6])}[SOLVER]


def make_data(n, rng):
    y = np.arange(n) % 2
    if DATASET == "circles":         # class 1: disk of radius 0.45; class 0: ring from 0.75 to 1
        u, angle = rng.random(n), rng.uniform(0, 2 * np.pi, n)
        y = 1 - y
        r = np.where(y == 1, 0.45 * np.sqrt(u), 0.75 + 0.25 * u)
        return np.c_[r * np.cos(angle), r * np.sin(angle)], y
    t = rng.uniform(0, np.pi, n)     # two interleaved half circles
    X = np.c_[np.where(y, 1 - np.cos(t), np.cos(t)) - 0.5, np.where(y, 0.5 - np.sin(t), np.sin(t)) - 0.25]
    return 0.85 * X + rng.normal(0, 0.08, (n, 2)), y


def velocity(h, t):
    """The network f(h, t). Also returns what backpropagation needs."""
    inputs = np.c_[h, np.full(len(h), t)]
    a = np.tanh(inputs @ p["W1"] + p["b1"])
    return a @ p["W2"] + p["b2"], (inputs, a)


def solve(X):
    """Integrate from t = 0 to 1. Returns the state after every step, and the caches of every evaluation."""
    h = np.c_[X, np.zeros((len(X), DIM - 2))]
    states, caches, dt = [h], [], 1 / SOLVER_STEPS
    for s in range(SOLVER_STEPS):
        k, step_cache = [], []
        for offset in OFFSETS:
            v, cache = velocity(h + offset * dt * k[-1] if offset else h, (s + offset) * dt)
            k.append(v)
            step_cache.append(cache)
        h = h + dt * sum(w * v for w, v in zip(WEIGHTS, k))
        states.append(h)
        caches.append(step_cache)
    return states, caches


def gradients(X, y):
    states, caches = solve(X)
    prob = 1 / (1 + np.exp(-(states[-1] @ p["w"] + p["c"])))
    d, dt = (prob - y) / len(y), 1 / SOLVER_STEPS
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["w"], g["c"] = states[-1].T @ d, d.sum(keepdims=True)
    dh = np.outer(d, p["w"])                         # sensitivity of the loss to the state: the adjoint
    for step_cache in reversed(caches):
        dk = [w * dt * dh for w in WEIGHTS]
        for i in reversed(range(len(OFFSETS))):               # last evaluation first
            inputs, a = step_cache[i]
            dz = (dk[i] @ p["W2"].T) * (1 - a**2)
            g["W2"] += a.T @ dk[i]
            g["b2"] += dk[i].sum(0)
            g["W1"] += inputs.T @ dz
            g["b1"] += dz.sum(0)
            d_start = (dz @ p["W1"].T)[:, :DIM]               # effect through the point where f was evaluated
            dh = dh + d_start
            if i > 0:
                dk[i - 1] = dk[i - 1] + OFFSETS[i] * dt * d_start
    return g


def score(X):
    return solve(X)[0][-1] @ p["w"] + p["c"]


# --- train with Adam, using all points in every step --------------------
DIM = 3 if AUGMENT else 2
rng = np.random.default_rng(SEED)
X, y = make_data(160, rng)
X_test, y_test = make_data(1000, rng)
p = {"W1": rng.normal(0, 1 / np.sqrt(DIM + 1), (DIM + 1, HIDDEN)), "b1": np.zeros(HIDDEN),
     "W2": rng.normal(0, 0.3 / np.sqrt(HIDDEN), (HIDDEN, DIM)), "b2": np.zeros(DIM),
     "w": rng.normal(0, 0.5, DIM), "c": np.zeros(1)}          # w, c: the linear classifier at the end
m, v = ({k: np.zeros_like(a) for k, a in p.items()} for _ in range(2))
for step in range(1, TRAIN_STEPS + 1):
    for k, g in gradients(X, y).items():
        m[k] += 0.1 * (g - m[k])
        v[k] += 0.001 * (g**2 - v[k])
        p[k] -= LEARNING_RATE * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained")
g = np.linspace(-1.3, 1.3, 160)
region = score(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)).reshape(160, 160)
left.contourf(g, g, region > 0, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.2)
states = np.array(solve(X)[0])                                # (time, point, dimension)
for i in range(0, len(X), 3):
    left.plot(*states[:, i, :2].T, color=f"C{y[i]}", lw=0.8, alpha=0.5)
for c in (0, 1):
    left.scatter(*X[y == c].T, s=12, color=f"C{c}", label=f"class {c}")
left.set(title="start points, their paths, and predicted classes", aspect="equal",
         xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xlabel="x₁", ylabel="x₂")
left.legend(loc="upper right", framealpha=0.8, frameon=True)

size = np.linalg.norm(p["w"])
along = p["w"] / size                                         # direction the classifier looks at
rest = states[-1] - np.outer(states[-1] @ along, along)
other = np.linalg.svd(rest - rest.mean(0))[2][0]              # widest direction at right angles to it
for c in (0, 1):
    right.scatter(states[-1][y == c] @ along, states[-1][y == c] @ other, s=12, color=f"C{c}")
right.axvline(-p["c"][0] / size, color="k", ls="--", label="linear classifier")
right.set(title="end points h(1)", xlabel="along the classifier's direction", ylabel="across")
right.legend()

print(f"{SOLVER}, {SOLVER_STEPS} steps, {len(OFFSETS) * SOLVER_STEPS} evaluations of f per pass, "
      f"state dimension {DIM}, {sum(a.size for a in p.values())} parameters")
print(f"training accuracy                      {np.mean((score(X) > 0) == y):.1%}")
print(f"test accuracy (1000 new points)        {np.mean((score(X_test) > 0) == y_test):.1%}")
if DATASET == "circles":
    a = np.radians(np.arange(360))
    circle = 1.25 * np.c_[np.cos(a), np.sin(a)]
    print(f"circle outside the ring called 'disk'  {np.mean(score(circle) > 0):.1%}")
plt.show()
