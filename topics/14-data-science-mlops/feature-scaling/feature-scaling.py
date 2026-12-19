"""Feature scaling & normalization.

A nearest-neighbour model looks at age and income. Which column it listens to
depends on the units and on the scaler, and one typo can ruin a fragile scaler.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SCALER = "none"   # none, standard, min-max, robust, ranks
UNIT = 1000       # income recorded in: 0.001 millions, 1 thousands, 1000 dollars
TYPOS = 0         # incomes entered in cents (100 times too large), 0 to 5
K = 15            # neighbours
N, N_TEST = 200, 1500
SEED = 4
SCALERS = ["none", "standard", "min-max", "robust", "ranks"]

rng = np.random.default_rng(SEED)


def people(n):
    """Age in years, income in thousand dollars; being above average in either one raises P(buys)."""
    z = rng.normal(size=(n, 2))
    buys = rng.random(n) < 1 / (1 + np.exp(-4 * z.sum(1)))
    return np.array([45, 50]) + 12 * z, buys.astype(int)


def fit_scaler(kind, col):
    """Measure the training column once; the returned function is then used for every other row."""
    if kind == "standard":
        return lambda v: (v - col.mean()) / col.std()
    if kind == "min-max":
        return lambda v: (v - col.min()) / (col.max() - col.min())
    if kind == "robust":
        q1, median, q3 = np.quantile(col, [0.25, 0.5, 0.75])
        return lambda v: (v - median) / (q3 - q1)
    if kind == "ranks":
        return lambda v: np.interp(v, np.sort(col), np.linspace(0, 1, len(col)))
    return lambda v: v


def vote_share(train, y, new):
    """Share of class 1 among the K nearest training rows."""
    d2 = ((new[:, None, :] - train[None, :, :])**2).sum(-1)
    return y[np.argpartition(d2, K - 1, axis=1)[:, :K]].mean(1)


# --- compute ------------------------------------------------------------
true_X, y = people(N)
X_test, y_test = people(N_TEST)
units = np.array([1, UNIT])
typo = np.arange(N) < TYPOS
X = true_X * units
X[typo, 1] *= 100

gx, gy = np.meshgrid(np.linspace(10, 80, 90), np.linspace(15, 85, 90))
grid = np.c_[gx.ravel(), gy.ravel()]
results = {}
for kind in SCALERS:
    scale = [fit_scaler(kind, X[:, j]) for j in (0, 1)]
    def transform(A, scale=scale):
        return np.c_[scale[0](A[:, 0]), scale[1](A[:, 1])]
    Z = transform(X)
    spread = Z[~typo].var(0)
    eig = np.linalg.eigvalsh(np.c_[np.ones(N), Z].T @ np.c_[np.ones(N), Z] / N)
    kappa = eig[-1] / abs(eig[0])
    results[kind] = {
        "Z": Z,
        "map": vote_share(Z, y, transform(grid * units)).reshape(gx.shape) if kind == SCALER else None,
        "accuracy": np.mean((vote_share(Z, y, transform(X_test * units)) > 0.5) == y_test),
        "income_share": spread[1] / spread.sum(),
        "kappa": kappa,
        "gd_steps": np.ceil(np.log(100) / np.log1p(2 / (kappa - 1))),   # best fixed step size, error / 100
    }
now = results[SCALER]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["ruler", "ruler"], ["map", "bars"]], figsize=(9, 6.5),
                             height_ratios=[1, 2.6], layout="constrained")
jitter = rng.uniform(-0.25, 0.25, N)
colors = np.where(y == 1, "C1", "C0")
for row, name in [(1, "age"), (0, "income")]:
    ax["ruler"].scatter(now["Z"][:, 1 - row], row + jitter, s=9, c=colors, alpha=0.7)
ax["ruler"].set(title=f"both columns on one ruler (scaler: {SCALER})", yticks=[0, 1], yticklabels=["income", "age"],
                xlabel="value after scaling")

m = ax["map"]
m.imshow(now["map"], origin="lower", extent=(10, 80, 15, 85), cmap="RdBu_r", vmin=-0.3, vmax=1.3, alpha=0.6, aspect="auto")
for c, label in [(0, "does not buy"), (1, "buys")]:
    m.scatter(*true_X[(y == c) & ~typo].T, s=16, color=f"C{c}", edgecolor="white", lw=0.5, label=label)
m.plot([10, 80], [85, 15], "k--", lw=1.3, label="best possible boundary")
m.grid(False)
m.set(title=f"what kNN with k = {K} learned", xlabel="age (years)", ylabel="income (thousand dollars)",
      xlim=(10, 80), ylim=(15, 85))
m.legend(loc="upper right", frameon=True)

acc = [results[s]["accuracy"] for s in SCALERS]
bars = ax["bars"].bar(SCALERS, acc, 0.65, color=["C2" if s == SCALER else "#99e3d4" for s in SCALERS])
ax["bars"].bar_label(bars, [f"{a:.0%}" for a in acc], padding=2)
ax["bars"].set(title="accuracy on new people", ylim=(0.5, 1))

print(f"{'scaler':<10}{'accuracy':>9}{'income share':>14}{'condition number':>18}{'GD steps':>10}")
for s in SCALERS:
    r = results[s]
    print(f"{s:<10}{r['accuracy']:>9.1%}{r['income_share']:>14.2%}{r['kappa']:>18.3g}{r['gd_steps']:>10.3g}")
plt.show()
