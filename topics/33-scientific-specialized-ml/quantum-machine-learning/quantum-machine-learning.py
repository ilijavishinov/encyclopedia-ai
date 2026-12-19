"""A small quantum circuit as a classifier, simulated exactly with numpy.

The circuit loads the two features again and again as rotation angles, with trainable rotations
in between. It is trained with the parameter-shift rule, as on a real quantum computer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUBITS = 2
LAYERS = 4                # how often the data are loaded; try 1
ENTANGLE = True
SHOTS = 1000              # measurements per circuit; 0 = infinitely many
SEED = 1
STEPS, BATCH, SCALE, STEEPNESS = 200, 32, 1.6, 4
MAX_QUBITS = 8            # for the plot of the barren plateau


def make_moons(n, rng, noise=0.15):
    y, t = np.arange(n) % 2, np.pi * rng.random(n)
    X = np.c_[np.where(y, 1 - np.cos(t), np.cos(t)) - 0.5, np.where(y, 0.5 - np.sin(t), np.sin(t)) - 0.25]
    return 0.8 * X + rng.normal(0, 0.8 * noise, (n, 2)), y


def rotate(state, qubit, angle, axis):
    """Rotate one qubit of many circuits at once; state has shape (circuits, 2, 2, ..., 2)."""
    state = np.moveaxis(state, qubit + 1, -1)
    half = angle.reshape([-1] + [1] * (state.ndim - 2)) / 2
    zero, one = state[..., 0], state[..., 1]
    if axis == "z":
        new = np.exp(-1j * half) * zero, np.exp(1j * half) * one
    else:
        new = np.cos(half) * zero - np.sin(half) * one, np.sin(half) * zero + np.cos(half) * one
    return np.moveaxis(np.stack(new, -1), -1, qubit + 1)


def entangling_signs(n):
    """Controlled-Z gates between neighbours (in a circle): they flip the sign of some amplitudes."""
    bits = np.indices((2,) * n)
    pairs = [] if n < 2 else [(0, 1)] if n == 2 else [(q, (q + 1) % n) for q in range(n)]
    return (-1.0) ** sum((bits[a] * bits[b] for a, b in pairs), np.zeros((2,) * n))


def circuit(X, theta, entangle=True):
    """Average measurement of qubit 1, one circuit per row. theta: (circuits, layers, qubits, 2)."""
    count, layers, n, _ = theta.shape
    state = np.zeros((count,) + (2,) * n, complex)
    state[(slice(None),) + (0,) * n] = 1
    signs = entangling_signs(n)
    for layer in range(layers):
        for q in range(n):
            state = rotate(state, q, SCALE * X[:, 0], "y")                          # load feature 1
            state = rotate(state, q, SCALE * X[:, 1] + theta[:, layer, q, 0], "z")  # feature 2 + trainable angle
            state = rotate(state, q, theta[:, layer, q, 1], "y")                    # trainable angle
        if entangle and layer < layers - 1:
            state = state * signs
    chance = (np.abs(state)**2).reshape(count, 2, -1).sum(-1)
    return chance[:, 0] - chance[:, 1]


def measure(z, rng):
    """A real machine only gives the average of SHOTS random results."""
    return z if SHOTS == 0 else 2 * rng.binomial(SHOTS, np.clip((1 + z) / 2, 0, 1)) / SHOTS - 1


def train(X, y, rng):
    shape = (LAYERS, QUBITS, 2)
    theta, m, v = rng.normal(0, 0.6, shape), 0, 0
    P = theta.size
    shifts = np.r_[np.zeros((1, P)), np.eye(P), -np.eye(P)] * np.pi / 2    # the circuit, then +- for every angle
    for step in range(1, STEPS + 1):
        i = rng.integers(len(X), size=BATCH)
        all_theta = np.tile((theta.ravel() + shifts).reshape(-1, *shape), (BATCH, 1, 1, 1))
        z = measure(circuit(np.repeat(X[i], 2 * P + 1, 0), all_theta, ENTANGLE), rng).reshape(BATCH, -1)
        slope = (z[:, 1:P + 1] - z[:, P + 1:]) / 2                                   # the parameter-shift rule
        error = 1 / (1 + np.exp(-STEEPNESS * z[:, 0])) - y[i]
        g = (STEEPNESS * error @ slope / BATCH).reshape(shape)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
        rate = 0.08 * (1 - 0.8 * step / STEPS)
        theta = theta - rate * m / (1 - 0.9**step) / (np.sqrt(v / (1 - 0.99**step)) + 1e-8)
    return theta


def waves(X, K=6):
    """The same kind of function without a quantum computer: products of waves in both features."""
    k, weight = np.arange(1, K + 1), np.exp(-np.arange(1, K + 1)**2 / 16)
    angle = [SCALE * k * x[:, None] for x in X.T]
    w = [np.c_[np.full(len(X), 0.5**0.5), weight * np.cos(a), weight * np.sin(a)] for a in angle]
    return (w[0][:, :, None] * w[1][:, None, :]).reshape(len(X), -1)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
(X, y), (X_test, y_test) = make_moons(200, rng), make_moons(1000, rng)
theta = train(X, y, rng)
W = waves(X)
ridge = np.linalg.solve(W.T @ W + np.eye(W.shape[1]), W.T @ (2 * y - 1))


def quantum(points):
    return circuit(points, np.tile(theta, (len(points), 1, 1, 1)), ENTANGLE)


acc_quantum = np.mean((measure(quantum(X_test), rng) > 0) == y_test)
acc_waves = np.mean((waves(X_test) @ ridge > 0) == y_test)
sizes, spread = np.arange(2, MAX_QUBITS + 1), {"2 layers": [], "4 layers per qubit": []}
for n in sizes:
    for name, layers in [("2 layers", 2), ("4 layers per qubit", 4 * n)]:
        angles, points = rng.uniform(0, 2 * np.pi, (150, layers, n, 2)), rng.uniform(-1, 1, (150, 2))
        up, down = angles.copy(), angles.copy()
        up[:, 0, 0, 1] += np.pi / 2
        down[:, 0, 0, 1] -= np.pi / 2
        spread[name].append(np.mean((circuit(points, up) - circuit(points, down))**2 / 4))

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
g = np.linspace(-1.3, 1.3, 70)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
for ax, f, title in [(axes[0], quantum, f"quantum circuit: {acc_quantum:.1%}"),
                     (axes[1], lambda p: waves(p) @ ridge, f"ordinary sum of waves: {acc_waves:.1%}")]:
    values = f(grid).reshape(70, 70)
    ax.contourf(g, g, np.clip(values, -1, 1), 12, cmap="PuOr_r", alpha=0.6)
    ax.contour(g, g, values, levels=[0], colors="k")
    ax.scatter(*X.T, c=np.where(y, "C1", "C0"), s=12)
    ax.set(title=title, xlabel="feature 1", ylabel="feature 2")
for name, values in spread.items():
    axes[2].semilogy(sizes, values, "o-", label=name)
axes[2].semilogy(sizes, 0.4 / 2.0**sizes, "k:", label="halves with every qubit")
if SHOTS:
    axes[2].axhspan(0, 1 / (2 * SHOTS), color="C3", alpha=0.2, label=f"noise of {SHOTS} shots")
axes[2].set(title="variance of one slope", xlabel="qubits")
axes[2].legend(fontsize=8)

runs = STEPS * BATCH * (2 * theta.size + 1) * (SHOTS or 1000)
print(f"quantum circuit        {acc_quantum:.1%} right on the test set, {theta.size} angles")
print(f"ordinary sum of waves  {acc_waves:.1%} right, fitted with one linear solve")
print(f"circuit runs needed on a real machine: {runs / 1e6:.0f} million")
print("variance of a slope, deep circuits:", ", ".join(f"{v:.4f}" for v in spread["4 layers per qubit"]))
plt.show()
