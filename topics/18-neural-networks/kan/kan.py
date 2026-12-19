"""Kolmogorov-Arnold networks (KAN): learn a curve on every connection.

A 2 - 3 - 1 network without weights or fixed activations: each edge is a
piecewise-linear function whose heights at the grid points are trained.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TARGET = "sq"          # sq, prod, exp, ring
GRID_SIZE = 9          # points per curve (3 to 25)
NOISE = 0.02           # noise in the training targets
STEPS = 3000
LEARNING_RATE = 0.01
HIDDEN = 3             # hidden nodes
HIDDEN_RANGE = 3       # the outer curves live on [-3, 3]
N_TRAIN = 300
SEED = 0

TARGETS = {            # name: (formula, function)
    "sq": ("x² + y²", lambda x, y: x**2 + y**2),
    "prod": ("sin(πx)·y", lambda x, y: np.sin(np.pi * x) * y),
    "exp": ("exp(sin(πx) + y²) / 4", lambda x, y: np.exp(np.sin(np.pi * x) + y**2) / 4),
    "ring": ("cos(3·√(x² + y²))", lambda x, y: np.cos(3 * np.hypot(x, y))),
}
formula, target = TARGETS[TARGET]


def hats(x, limit):
    """Values and slopes of the triangular basis functions at x: two arrays (len(x), GRID_SIZE).

    A curve with heights c is then simply B @ c, and its slope is dB @ c.
    """
    spacing = 2 * limit / (GRID_SIZE - 1)
    position = (np.clip(x, -limit, limit) + limit) / spacing
    left = np.minimum(position.astype(int), GRID_SIZE - 2)        # grid point to the left of x
    rows, share = np.arange(len(x)), position - left
    B, dB = np.zeros((len(x), GRID_SIZE)), np.zeros((len(x), GRID_SIZE))
    B[rows, left], B[rows, left + 1] = 1 - share, share
    inside = np.abs(x) <= limit                                   # flat outside the grid
    dB[rows, left], dB[rows, left + 1] = inside * -1 / spacing, inside / spacing
    return B, dB


def predict(x, y):
    h = hats(x, 1)[0] @ inner[:, 0].T + hats(y, 1)[0] @ inner[:, 1].T    # each hidden node adds two curves
    return offset + sum(hats(h[:, q], HIDDEN_RANGE)[0] @ outer[q] for q in range(HIDDEN))


def gradients():
    """Backpropagation of the mean squared error to all curve heights."""
    h = Bx @ inner[:, 0].T + By @ inner[:, 1].T
    basis = [hats(h[:, q], HIDDEN_RANGE) for q in range(HIDDEN)]
    output = offset + sum(B @ outer[q] for q, (B, _) in enumerate(basis))
    error = 2 * (output - t) / N_TRAIN
    d_outer = np.array([B.T @ error for B, _ in basis])
    d_h = np.array([error * (dB @ outer[q]) for q, (_, dB) in enumerate(basis)])   # slope of each outer curve
    d_inner = np.stack([d_h @ Bx, d_h @ By], axis=1)
    return [d_inner, d_outer, np.array([error.sum()])]


# --- train with Adam ----------------------------------------------------
rng = np.random.default_rng(SEED)
x, y = rng.uniform(-1, 1, (2, N_TRAIN))
t = target(x, y) + rng.normal(0, NOISE, N_TRAIN)
Bx, By = hats(x, 1)[0], hats(y, 1)[0]

inner_grid, outer_grid = np.linspace(-1, 1, GRID_SIZE), np.linspace(-HIDDEN_RANGE, HIDDEN_RANGE, GRID_SIZE)
inner = inner_grid * rng.normal(0, 0.2, (HIDDEN, 2, 1))        # every curve starts as a straight line
outer = outer_grid * np.full((HIDDEN, 1), 0.5)
offset = np.zeros(1)
params = [inner, outer, offset]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]

centres = -1 + 2 * (np.arange(20) + 0.5) / 20
x_test, y_test = (a.ravel() for a in np.meshgrid(centres, centres))
history = [np.mean((predict(x_test, y_test) - target(x_test, y_test))**2)]
for step in range(1, STEPS + 1):
    for p, g, mi, vi in zip(params, gradients(), m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    if step % 20 == 0:
        history.append(np.mean((predict(x_test, y_test) - target(x_test, y_test))**2))

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 9), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.4])
a1, a2, a3 = top.subplots(1, 3, width_ratios=[1, 1, 1.2])
g = np.linspace(-1, 1, 80)
gx, gy = (a.ravel() for a in np.meshgrid(g, g))
truth = target(gx, gy)
for a, z, title in [(a1, truth, f"target: {formula}"), (a2, predict(gx, gy), "KAN")]:
    a.imshow(z.reshape(80, 80), origin="lower", extent=(-1, 1, -1, 1), vmin=truth.min(), vmax=truth.max())
    a.set(title=title, xlabel="x", ylabel="y")
    a.grid(False)
a3.semilogy(np.arange(len(history)) * 20, history)
a3.set(title="test MSE", xlabel="training step")

for q, row in enumerate(bottom.subplots(HIDDEN, 3, sharex="col", squeeze=False)):
    row[0].plot(inner_grid, inner[q, 0], ".-", color=f"C{q}")     # linear between the trained heights
    row[1].plot(inner_grid, inner[q, 1], ".-", color=f"C{q}")
    row[2].plot(outer_grid, outer[q], ".-", color="k")
    h = Bx @ inner[q, 0] + By @ inner[q, 1]
    row[2].axvspan(h.min(), h.max(), color=f"C{q}", alpha=0.12)
    row[0].set_ylabel(f"hidden node {q + 1}")
    if q == 0:
        for a, title in zip(row, ["learned φ(x)", "learned φ(y)", "outer curve Φ(h), shaded: in use"]):
            a.set_title(title)
for a, name in zip(row, ["x", "y", "h = φ(x) + φ(y)"]):
    a.set_xlabel(name)

print(f"target            {formula}")
print(f"learnable curves  {3 * HIDDEN}, {sum(p.size for p in params)} parameters")
print(f"test MSE          {history[0]:.3g} -> {history[-1]:.3g} after {STEPS} steps")
print(f"target variance   {target(x_test, y_test).var():.3g}  (error of always predicting the mean)")
plt.show()
