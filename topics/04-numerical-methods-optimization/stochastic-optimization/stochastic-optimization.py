"""Stochastic optimization: SGD's noise floor and variance reduction.

Fits a 2-weight linear regression with full-batch gradient descent, SGD with
constant and decaying steps, and SVRG, all on the same gradient budget.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STEP = 0.05        # step size η of the stochastic methods, 0.001 .. 1
BATCH = 1          # mini-batch size, 1 .. 64
LABEL_NOISE = 0.5  # σ, the source of the gradient noise at the optimum, 0 .. 1.5
KAPPA = 10         # condition number L/μ of the population problem, 1 .. 50
EPOCHS = 30
N = 200            # training examples
SEED = 0

rng = np.random.default_rng(SEED)

# --- data: x is an elongated Gaussian rotated by 30°, y = x·w_true + noise ---
angle = np.pi / 6
rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
X = rng.normal(size=(N, 2)) * [1, 1 / np.sqrt(KAPPA)] @ rotation.T
y = X @ [1.5, -1.0] + LABEL_NOISE * rng.normal(size=N)

H = X.T @ X / N                             # Hessian of the mean squared error / 2
w_star = np.linalg.solve(H, X.T @ y / N)    # exact minimiser (normal equations)
mu, L = np.linalg.eigvalsh(H)               # smallest and largest curvature


def excess(w):
    """f(w) - f*. For a quadratic this is exactly 1/2 (w-w*)' H (w-w*)."""
    d = np.asarray(w) - w_star
    return 0.5 * np.sum(d @ H * d, axis=-1)


def gradient(w, rows=slice(None)):
    """Average gradient of 1/2 (x·w - y)^2 over the chosen examples (default: all)."""
    return X[rows].T @ (X[rows] @ w - y[rows]) / len(X[rows])


# --- each optimiser yields its weights after every epoch (N per-example gradients) ---
def gradient_descent(w):
    while True:
        w = w - gradient(w) / L
        yield w, [w]


def sgd(w, decay):
    epoch = 0
    while True:
        path = []
        for t in range(int(np.ceil(N / BATCH))):
            eta = STEP / (1 + epoch + t * BATCH / N) if decay else STEP
            w = w - eta * gradient(w, rng.integers(N, size=BATCH))
            path.append(w)
        epoch += 1
        yield w, path


def svrg(w):
    steps_left = 0
    while True:
        used, path = 0, []
        while used < N:
            if steps_left == 0:             # new snapshot: costs a full pass over the data
                snapshot, full = w, gradient(w)
                steps_left = int(np.ceil(2 * N / BATCH))
                used += N
                continue
            rows = rng.integers(N, size=BATCH)
            w = w - STEP * (gradient(w, rows) - gradient(snapshot, rows) + full)
            path.append(w)
            steps_left -= 1
            used += 2 * BATCH               # two gradients per example
        yield w, path


# --- run ----------------------------------------------------------------
w0 = w_star + [-2.6, 2.2]
methods = {"full-batch GD (η = 1/L)": (gradient_descent(w0), "C3"),
           "SGD, constant η": (sgd(w0, decay=False), "C7"),
           "SGD, η/(1 + epoch)": (sgd(w0, decay=True), "C2"),
           "SVRG, constant η": (svrg(w0), "C0")}
loss, paths = {}, {}
for name, (optimiser, _) in methods.items():
    loss[name], paths[name] = [excess(w0)], [w0]
    for _ in range(EPOCHS):
        w, path = next(optimiser)
        loss[name].append(excess(w))
        paths[name] += path
        if loss[name][-1] > 1e12:           # diverged: stop before it overflows
            loss[name][-1] = np.inf
            break

# gradient noise at the optimum and the floor it causes (small-η theory for a quadratic)
residual = X @ w_star - y
noise = np.mean(np.sum((residual[:, None] * X)**2, axis=1))
floor = STEP * noise / (4 * BATCH)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
g = np.linspace(-3.2, 3.2, 200)
grid = np.stack(np.meshgrid(w_star[0] + g, w_star[1] + g), -1)
extent = [w_star[0] - 3.2, w_star[0] + 3.2, w_star[1] - 3.2, w_star[1] + 3.2]
left.imshow(np.sqrt(excess(grid)), origin="lower", extent=extent, alpha=0.5)
for name, (_, color) in methods.items():
    path = np.array(paths[name])
    left.plot(*path[::1 if "GD (" in name else max(1, 25 // BATCH)].T, color=color, lw=1.4)
    left.plot(*path[-1], "o", color=color, ms=6)
    right.plot(np.log10(np.maximum(loss[name], 1e-16)), color=color, lw=2, label=name)
left.plot(*w_star, "kx", ms=8, mew=2)
left.grid(False)
left.set(title="paths of the weights (× = minimum, pale = low loss)", xlabel="w₁", ylabel="w₂",
         xlim=extent[:2], ylim=extent[2:])
if floor > 1e-16:
    right.axhline(np.log10(floor), color="C7", ls="--", lw=1.2, label="predicted SGD floor η·tr Σ / (4|B|)")
right.set(title="distance to the minimum loss", xlabel="epochs (N per-example gradients each)",
          ylabel="log₁₀ (f − f*)", ylim=(-12.5, 1.5), xlim=(0, EPOCHS))
right.legend(loc="lower left")

print(f"L / μ (measured)           {L:.3f} / {mu:.3f}")
print(f"gradient noise tr Σ at w*  {noise:.3f}")
print(f"predicted SGD floor        {floor:.1e}")
print(f"{'f − f*':<27}{'epoch 1':<11}{f'epoch {EPOCHS}':<11}mean of 2nd half")
for name, v in loss.items():
    if np.isfinite(v[-1]):
        print(f"{name:<27}{v[1]:<11.1e}{v[-1]:<11.1e}{np.mean(v[EPOCHS // 2:]):.1e}")
    else:
        print(f"{name:<27}diverged in epoch {len(v) - 1}")
plt.show()
