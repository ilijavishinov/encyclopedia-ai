"""Kernel ridge regression.

One linear system turns noisy points into a smooth curve. The same solve gives the
leave-one-out error for every penalty, which is how the penalty is chosen.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KERNEL = "rbf"        # rbf, laplace, linear
LENGTH_SCALE = 0.1    # width of the hills
PENALTY = 0.316       # lambda
N = 40
NOISE = 0.3
SEED = 1


def truth(x):
    return 0.9 * np.sin(2 * np.pi * x) + 0.5 * np.sin(5.2 * np.pi * x + 0.6)


def kernel(a, b):
    d = a[:, None] - b[None, :]
    if KERNEL == "linear":
        return 1 + a[:, None] * b[None, :]
    if KERNEL == "laplace":
        return np.exp(-abs(d) / LENGTH_SCALE)
    return np.exp(-d**2 / (2 * LENGTH_SCALE**2))


rng = np.random.default_rng(SEED)
x = rng.uniform(0, 1, N)
y = truth(x) + rng.normal(0, NOISE, N)
grid = np.linspace(0, 1, 260)

# One eigendecomposition K = U diag(s) U' answers the question for every penalty at once.
K, K_grid = kernel(x, x), kernel(grid, x)
s, U = np.linalg.eigh(K)
s, U = np.maximum(s[::-1], 1e-13), U[:, ::-1]


def solve(penalty):
    """alpha = (K + penalty I)^-1 y, written with the eigenvectors, plus all the scores."""
    keep = s / (s + penalty)                    # share of each pattern that survives
    alpha = U @ (U.T @ y / (s + penalty))
    residual = y - U @ (keep * (U.T @ y))
    leverage = (U**2 * keep).sum(axis=1)        # how much each point determines its own prediction
    curve = K_grid @ alpha
    return {"alpha": alpha, "keep": keep, "curve": curve, "df": keep.sum(),
            "training": np.sqrt(np.mean(residual**2)),
            "leave-one-out": np.sqrt(np.mean((residual / (1 - leverage)) ** 2)),
            "new data": np.sqrt(np.mean((curve - truth(grid)) ** 2) + NOISE**2)}


fit = solve(PENALTY)
penalties = np.logspace(-7, 2, 91)
path = [solve(p) for p in penalties]
best = penalties[np.argmin([p["leave-one-out"] for p in path])]

# check the shortcut formula: really leave out each point and refit
left_out = []
for i in range(N):
    others = np.arange(N) != i
    a = np.linalg.solve(K[np.ix_(others, others)] + PENALTY * np.eye(N - 1), y[others])
    left_out.append(y[i] - K[i, others] @ a)
slow_loo = np.sqrt(np.mean(np.square(left_out)))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["scores", "filter"]], figsize=(9, 7),
                             height_ratios=[1.5, 1], layout="constrained")
hills = K_grid * fit["alpha"]
ax["fit"].plot(grid, hills, color="C2", lw=0.8, alpha=0.4)
ax["fit"].plot([], [], color="C2", lw=1, label="hills, one per point")
ax["fit"].plot(grid, truth(grid), "--", color="0.4", label="true function")
ax["fit"].plot(x, y, "C0o", ms=5, label="training data")
ax["fit"].plot(grid, fit["curve"], "C1", lw=2.5, label="kernel ridge fit = sum of the hills")
ax["fit"].set(title=f"{KERNEL} kernel, λ = {PENALTY}", xlabel="x", ylabel="y", ylim=(-2.4, 2.4))
ax["fit"].legend(ncols=2)
for name, color in [("training", "C0"), ("leave-one-out", "C3"), ("new data", "C6")]:
    ax["scores"].semilogx(penalties, [p[name] for p in path], color=color, label=name)
ax["scores"].axvline(PENALTY, color="k", ls=":")
ax["scores"].set(title="choosing the penalty", xlabel="λ", ylabel="RMS error", ylim=(0, 1.2))
ax["scores"].legend()
ax["filter"].bar(np.arange(1, 21), fit["keep"][:20], color="C1")
ax["filter"].set(title="share of each pattern kept", xlabel="pattern (smooth to wiggly)", ylim=(0, 1.05))

print(f"training RMSE         {fit['training']:.3f}")
print(f"leave-one-out RMSE    {fit['leave-one-out']:.3f}   (by actually refitting {N} times: {slow_loo:.3f})")
print(f"RMSE on new data      {fit['new data']:.3f}   noise floor {NOISE}")
print(f"effective df          {fit['df']:.1f} of {N}")
print(f"largest weight        {abs(fit['alpha']).max():.2f}")
print(f"best λ by LOO         {best:.2g}")
plt.show()
