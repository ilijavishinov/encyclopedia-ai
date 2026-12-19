"""Imputation in practice: mean, kNN & MICE.

Hides cells of a table at random, fills them in five ways, and compares the fills with
the hidden truth. MICE starts from the column means and improves them round by round.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHAPE = "linear"     # linear, curved, groups: how the four columns are related
METHOD = "MICE"      # shown in the scatter plot: mean, kNN, MICE, MICE squares, MICE noise
ROUND = 3            # MICE round shown in the scatter plot, 0 to 10
K = 8                # neighbours for kNN
MISSING = 0.3        # share of hidden cells
N, ROUNDS = 240, 10
SEED = 3

rng = np.random.default_rng(SEED)


def make_table():
    e = rng.normal(size=(N, 4))
    if SHAPE == "linear":       # two hidden factors z, w drive all four columns
        z, w = rng.normal(size=(2, N))
        X = np.c_[z, 0.9 * z + 0.4 * w, w, z - 0.8 * w] + 0.25 * e
    elif SHAPE == "curved":     # one hidden position t, four waves
        t = rng.uniform(-1, 1, N)
        X = np.c_[t, np.cos(3.5 * t), np.sin(4.5 * t), np.cos(6 * t + 1)] + np.array([0.08, 0.12, 0.12, 0.12]) * e
    else:                       # five groups with their own typical values
        centres = np.array([[-1.3, 0.9, 0.2, -1.2], [-0.7, -1.2, 1.3, 0.8], [0.1, 1.3, -1.2, 1.1],
                            [0.8, -0.3, 0.9, -0.9], [1.4, 0.4, -0.5, 0.5]])
        X = centres[rng.integers(5, size=N)] + 0.2 * e
    return (X - X.mean(0)) / X.std(0)


def fill_mean(X):
    return np.where(np.isnan(X), np.nanmean(X, axis=0), X)


def fill_knn(X):
    known = ~np.isnan(X)
    zero = np.where(known, X, 0)
    both = known[:, None] & known[None]                       # columns known in both rows
    d2 = (((zero[:, None] - zero[None])**2) * both).sum(-1) * X.shape[1] / np.maximum(both.sum(-1), 1)
    d2[both.sum(-1) == 0] = np.inf                            # nothing in common: not comparable
    np.fill_diagonal(d2, np.inf)
    out = fill_mean(X)
    for i, j in zip(*np.where(~known)):
        donors = np.where(known[:, j] & np.isfinite(d2[i]))[0]
        nearest = donors[np.argsort(d2[i, donors], kind="stable")[:K]]
        out[i, j] = X[nearest, j].mean()
    return out


def mice(X, squares=False, noise=False):
    """Returns the filled table after 0, 1, ..., ROUNDS rounds."""
    hidden, Z = np.isnan(X), fill_mean(X)
    history = [Z.copy()]
    for _ in range(ROUNDS):
        for j in range(X.shape[1]):
            others = np.delete(Z, j, axis=1)
            A = np.c_[np.ones(N), others, others**2] if squares else np.c_[np.ones(N), others]
            seen = ~hidden[:, j]
            ridge = 0.5 * np.eye(A.shape[1])                  # a little ridge keeps the solve stable
            ridge[0, 0] = 0
            w = np.linalg.solve(A[seen].T @ A[seen] + ridge, A[seen].T @ Z[seen, j])
            residual = Z[seen, j] - A[seen] @ w
            sd = np.sqrt(residual @ residual / (seen.sum() - len(w)))
            fill = np.clip(A[~seen] @ w, -4, 4)
            Z[~seen, j] = fill + (sd * rng.normal(size=len(fill)) if noise else 0)
        history.append(Z.copy())
    return history


# --- compute ------------------------------------------------------------
truth = make_table()
hide = rng.random(truth.shape) < MISSING
while (bad := hide.all(1)).any():                             # keep at least one value in every row
    hide[bad] = rng.random((bad.sum(), 4)) < MISSING
table = np.where(hide, np.nan, truth)

fills = {"mean": [fill_mean(table)], "kNN": [fill_knn(table)], "MICE": mice(table),
         "MICE squares": mice(table, squares=True), "MICE noise": mice(table, noise=True)}
errors = {m: [np.sqrt(np.mean((T - truth)[hide]**2)) for T in h] for m, h in fills.items()}

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
shown = fills[METHOD][min(ROUND, len(fills[METHOD]) - 1)]
partly = hide[:, 0] | hide[:, 1]
a.plot([truth[partly, 0], shown[partly, 0]], [truth[partly, 1], shown[partly, 1]], color="C1", lw=0.7, alpha=0.4)
a.scatter(*truth[~partly, :2].T, s=16, color="C0", label="both values known")
a.scatter(*truth[partly, :2].T, s=12, facecolor="none", edgecolor="0.5", lw=0.7, label="where it really was")
a.scatter(*shown[partly, :2].T, s=18, color="C1", label="at least one filled in")
a.set(title=f"{METHOD}" + (f" after {ROUND} rounds" if "MICE" in METHOD else ""), xlabel="column 1", ylabel="column 2")
a.legend(loc="upper left", frameon=True)

styles = {"mean": ("0.4", "--"), "kNN": ("C2", "--"), "MICE": ("C0", "-"), "MICE squares": ("C6", "-"), "MICE noise": ("C3", "-")}
for m, (color, ls) in styles.items():
    e = errors[m] if len(errors[m]) > 1 else errors[m] * (ROUNDS + 1)
    b.plot(e, color=color, ls=ls, lw=3 if m == METHOD else 1.6, label=m)
b.set(title="error of the fills", xlabel="MICE round", ylabel="RMSE (in standard deviations)", ylim=(0, None))
b.legend()

print(f"{SHAPE} data, {hide.sum()} of {hide.size} cells hidden")
print(f"{'method':<15}{'error':>7}{'÷ mean':>9}{'spread of fills ÷ true':>25}")
for m, h in fills.items():
    print(f"{m:<15}{errors[m][-1]:>7.2f}{errors[m][-1] / errors['mean'][0]:>9.0%}{h[-1][hide].std() / truth[hide].std():>25.0%}")
plt.show()
