"""Counterfactual explanations: the smallest change that flips a decision.

Trains a credit model on simulated applicants, then searches for the cheapest change that
gets one rejected applicant approved, and checks whether retrained models would agree.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
APPLICANT = (34, 14)         # income (thousand per year), savings (thousand)
TARGET = 0.7                 # required approval probability
STAY_NEAR_DATA = False       # True: only accept points in regions where applicants exist
SEED = 5
N, RETRAINED = 240, 40

rng = np.random.default_rng(SEED)
CENTRE, SCALE = np.array([50, 25]), np.array([18, 12])
x0 = np.array(APPLICANT, float)


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


def features(X):
    """All terms up to degree 3 of standardised income a and savings b."""
    a, b = ((np.asarray(X) - CENTRE) / SCALE).T
    return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b, a**3, a * a * b, a * b * b, b**3], -1)


def fit(X, y, steps=10):
    """Logistic regression with a small ridge penalty, by Newton's method."""
    F, w = features(X), np.zeros(10)
    for _ in range(steps):
        p = sigmoid(F @ w)
        w -= np.linalg.solve((F.T * (p * (1 - p))) @ F + np.eye(10), F.T @ (p - y) + w)
    return w


def density(points, width=0.35):
    """How many applicants are near each point (smooth count)."""
    d2 = (((np.asarray(points)[:, None] - X[None]) / SCALE) ** 2).sum(-1)
    return np.exp(-d2 / (2 * width**2)).mean(1)


# --- applicants and models ----------------------------------------------
a, b = rng.normal(size=(2, N))
X = np.c_[np.clip(50 + 18 * a, 10, 105), np.clip(25 + 12 * (0.85 * a + np.sqrt(1 - 0.85**2) * b), 0, 60)]
y = (rng.random(N) < sigmoid(2.1 * ((X - CENTRE) / SCALE).sum(1))).astype(float)
w = fit(X, y)
resamples = rng.integers(0, N, (RETRAINED, N))
others = np.array([fit(X[i], y[i]) for i in resamples])
MAD = np.median(abs(X - np.median(X, 0)), 0)
need = np.log(TARGET / (1 - TARGET))                     # the target as log-odds


# --- exact search on a fine grid ----------------------------------------
incomes = np.union1d(np.arange(10, 105.1, 0.5), x0[0])
savings = np.union1d(np.arange(0, 60.1, 0.5), x0[1])
grid = np.stack(np.meshgrid(incomes, savings), -1).reshape(-1, 2)
change = abs(grid - x0) / MAD
good = features(grid) @ w >= need
if STAY_NEAR_DATA:
    good &= density(grid) >= np.quantile(density(X), 0.05)
OPTIONS = {                                              # name: (cost to minimise, which points are allowed)
    "fewest changes (L1)": (change.sum(1), good),
    "many small changes (L2)": ((change**2).sum(1), good),
    "only income": (change.sum(1), good & (change[:, 1] == 0)),
    "only savings": (change.sum(1), good & (change[:, 0] == 0)),
}
found = {}
for name, (cost, allowed) in OPTIONS.items():
    if allowed.any():
        found[name] = grid[np.argmin(np.where(allowed, cost, np.inf))]


# --- gradient search in the style of Wachter et al. ----------------------
def gradient_search(squared):
    """Minimise distance + lam * (missing log-odds)^2 and raise lam until the target is reached."""
    d, lam, path = np.zeros(2), 0.02, [x0]
    for k in range(1, 401):
        p = x0 + d * MAD
        missing = need - features(p[None])[0] @ w
        if missing < 0.02:
            break
        # slope of the log-odds per MAD, by finite differences
        h = 1e-4 * np.diag(MAD)
        g = (features(p + h) - features(p - h)) @ w / 2e-4
        step = 0.5 / (1 + lam * g @ g)
        u = d + step * 2 * lam * missing * g             # pull towards approval ...
        d = u / (1 + 2 * step) if squared else np.sign(u) * np.maximum(abs(u) - step, 0)   # ... and back home
        d = (np.clip(x0 + d * MAD, [10, 0], [105, 60]) - x0) / MAD
        lam *= 1.5 if k % 8 == 0 else 1
        path.append(x0 + d * MAD)
    return np.array(path)


paths = {"L1": gradient_search(False), "L2": gradient_search(True)}

# --- draw ---------------------------------------------------------------
fig, (ax, bars) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[2.6, 1], layout="constrained")
gx, gy = np.meshgrid(np.linspace(10, 105, 200), np.linspace(0, 60, 150))
logit = features(np.stack([gx, gy], -1).reshape(-1, 2)) @ np.vstack([w, others[:12]]).T
ax.imshow(sigmoid(logit[:, 0]).reshape(gx.shape), origin="lower", extent=(10, 105, 0, 60), cmap="RdBu",
          vmin=-0.3,
          vmax=1.3, alpha=0.6, aspect="auto")
for k in range(1, logit.shape[1]):
    ax.contour(gx, gy, logit[:, k].reshape(gx.shape), levels=[0], colors="0.6", linewidths=0.7)
ax.contour(gx, gy, logit[:, 0].reshape(gx.shape), levels=[0], colors="k", linewidths=2)
ax.contour(gx, gy, logit[:, 0].reshape(gx.shape), levels=[need], colors="k", linestyles="--", linewidths=1.2)
ax.scatter(*X.T, s=12, c=np.where(y == 1, "C0", "C1"))
for (name, path), color in zip(paths.items(), ["C2", "C3"]):
    ax.plot(*path.T, color=color, lw=2.5, label=f"gradient search, {name}")
for (name, point), mark in zip(found.items(), "osD^"):
    ax.plot(*point, mark, color="C6", ms=9, mec="white", label=name)
ax.plot(*x0, "k*", ms=16, label="applicant")
ax.grid(False)
ax.legend(loc="lower right", frameon=True)
ax.set(title="black: border of the model (dashed: target), grey: retrained models", xlabel="income",
       ylabel="savings")

print(f"approval probability now: {sigmoid(features(x0[None])[0] @ w):.0%}, required: {TARGET:.0%}")
print(f"{'':<24} {'income':>7} {'savings':>8} {'size':>6} {'survives retraining':>20}")
for i, (name, point) in enumerate(found.items()):
    size, survives = (abs(point - x0) / MAD).sum(), np.mean(others @ features(point[None])[0] >= 0)
    bars.barh(i, size, color="C6", alpha=0.6)
    bars.text(size, i, f" {survives:.0%}", va="center")
    print(f"{name:<24} {point[0] - x0[0]:>+7.1f} {point[1] - x0[1]:>+8.1f} {size:>6.2f} {survives:>20.0%}")
for name, path in paths.items():
    d = path[-1] - x0
    print(f"{'gradient search, ' + name:<24} {d[0]:>+7.1f} {d[1]:>+8.1f} {(abs(d) / MAD).sum():>6.2f}")
bars.set(yticks=range(len(found)), yticklabels=found, xlabel="size of the change (sum of changes / MAD)",
         title="percent: share of retrained models that would also approve")
bars.invert_yaxis()
plt.show()
