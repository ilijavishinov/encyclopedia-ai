"""Support vector regression.

Fits a curve with a tube of half-width EPSILON around it. Points inside the tube
have no influence; the pull of every other point is limited to C.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPSILON = 0.25       # half-width of the tube
C = 3.16             # price of an error, and the largest possible pull
KERNEL = "rbf"       # rbf, linear
LENGTH_SCALE = 0.3
NOISE = 0.25
OUTLIERS = 0         # 0 to 6
N = 50
SEED = 2


def truth(x):
    return np.sin(1.6 * np.pi * x) + 0.6 * x


def kernel(a, b):
    """The constant 10 acts as an offset b that is almost free of charge."""
    if KERNEL == "linear":
        return 10 + a[:, None] * b
    return 10 + np.exp(-((a[:, None] - b) ** 2) / (2 * LENGTH_SCALE**2))


def fit_svr(K, y, eps, sweeps=1500):
    """Dual coordinate ascent: the best pull of one point, given the others, has a closed form."""
    pull, f = np.zeros(len(y)), np.zeros(len(y))
    for _ in range(sweeps):
        biggest = 0
        for i in range(len(y)):
            wanted = y[i] - f[i] + K[i, i] * pull[i]
            shrunk = np.sign(wanted) * max(abs(wanted) - eps, 0)   # the tube: small errors become 0
            change = np.clip(shrunk / K[i, i], -C, C) - pull[i]    # the limit: no pull beyond C
            if change:
                pull[i] += change
                f += change * K[i]
                biggest = max(biggest, abs(change))
        if biggest < 1e-4 * C:
            break
    return pull


rng = np.random.default_rng(SEED)
x = 2 * (np.arange(N) + 0.2 + 0.6 * rng.uniform(size=N)) / N
y = truth(x) + rng.normal(0, NOISE, N)
bad = 5 + 4 * np.arange(OUTLIERS)
y[bad] = 4 + 0.4 * rng.uniform(size=OUTLIERS)
grid = np.linspace(0, 2, 201)
K, K_grid = kernel(x, x), kernel(grid, x)


def error_on_new_data(curve):
    return np.sqrt(np.mean((curve - truth(grid)) ** 2) + NOISE**2)


pull = fit_svr(K, y, EPSILON)
curve = K_grid @ pull
residual = y - K @ pull
support = abs(pull) > 1e-6 * C
at_limit = abs(pull) > C * (1 - 1e-6)
ridge = K_grid @ np.linalg.solve(K + np.eye(N) / (2 * C), y)   # squared loss, same kernel

widths = np.linspace(0, 1, 11)
sweep = [fit_svr(K, y, e, sweeps=300) for e in widths]
share = [np.mean(abs(p) > 1e-6 * C) for p in sweep]
rmse = [error_on_new_data(K_grid @ p) for p in sweep]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["loss", "sweep"]], figsize=(9, 7),
                             height_ratios=[1.6, 1], layout="constrained")
groups = [(~support, "C0", "inside: no pull"), (support & ~at_limit, "C3", "on the wall"),
          (at_limit, "C7", "outside: full pull C")]
ax["fit"].fill_between(grid, curve - EPSILON, curve + EPSILON, color="C1", alpha=0.2)
ax["fit"].plot(grid, truth(grid), ":", color="0.4", label="true function")
ax["fit"].plot(grid, ridge, "--", color="C6", label="kernel ridge (squared loss)")
ax["fit"].plot(grid, curve, "C1", lw=2.5, label="SVR with its tube")
for mask, color, name in groups:
    ax["fit"].plot(x[mask], y[mask], "o", color=color, ms=5.5, mec="white", label=name)
    loss = np.maximum(abs(residual[mask]) - EPSILON, 0)
    ax["loss"].plot(residual[mask], loss, "o", color=color, ms=4.5)
ax["fit"].set(title=f"{support.sum()} of {N} points are support vectors", xlabel="x", ylabel="y")
ax["fit"].legend(ncols=3, loc="upper left")
ax["fit"].set_ylim(-1.6, 4.6)
r = np.linspace(-2, 2, 400)
ax["loss"].plot(r, np.maximum(abs(r) - EPSILON, 0), "C1", label="ε-insensitive", zorder=0)
ax["loss"].plot(r, r**2, "--", color="C6", label="squared", zorder=0)
ax["loss"].set(title="loss of each point", xlabel="residual", xlim=(-2, 2), ylim=(-0.05, 2))
ax["loss"].legend()
ax["sweep"].plot(widths, share, "C3", label="share of support vectors")
ax["sweep"].plot(widths, rmse, "C2", label="RMSE on new data")
ax["sweep"].axvline(EPSILON, color="k", ls=":")
ax["sweep"].set(title="wider tube, fewer support vectors", xlabel="ε", ylim=(0, 1.05))
ax["sweep"].legend()

print(f"support vectors       {support.sum()} of {N}")
print(f"at the limit ±C       {at_limit.sum()}")
print(f"RMSE on new data      SVR {error_on_new_data(curve):.3f}, kernel ridge {error_on_new_data(ridge):.3f}")
print(f"noise floor           {NOISE}")
plt.show()
