"""Resampling for class imbalance: over, under & SMOTE.

Balances a rare class in three ways, retrains the model, and shows that the precision-recall
curve hardly changes: what moves is the point that a threshold of 0.5 picks on it.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "over"       # none, under, over, smote
MODEL = "logistic"    # logistic (with squares), neighbours (15 nearest)
RARE = 0.05           # share of rare cases
TARGET = 0.5          # share of rare cases after resampling
SMOTE_K = 5
CORRECT = False       # undo the artificial class mix in the probabilities
ROWS = 800
SEED = 3

rng = np.random.default_rng(SEED)
GROUPS = [(0.6, (1.7, 1.2), 0.5), (0.4, (-1.6, 1.6), 0.45)]      # rare class: share, centre, SD


def make_data():
    n1 = max(2, round(ROWS * RARE))
    g = (rng.random(n1) > 0.6).astype(int)
    centre, sd = np.array([c for _, c, _ in GROUPS])[g], np.array([s for *_, s in GROUPS])[g]
    rare = centre + sd[:, None] * rng.normal(size=(n1, 2))
    return rng.normal(size=(ROWS - n1, 2)), rare


def resample(common, rare):
    """Returns the two classes after resampling, and the added points."""
    none = np.empty((0, 2))
    if METHOD == "none" or len(rare) / (len(rare) + len(common)) >= TARGET:
        return common, rare, none
    if METHOD == "under":
        keep = round(len(rare) * (1 - TARGET) / TARGET)
        return common[rng.choice(len(common), keep, replace=False)], rare, none
    need = round(len(common) * TARGET / (1 - TARGET)) - len(rare)
    i = rng.integers(len(rare), size=need)
    if METHOD == "over":
        extra = rare[i]
    else:                                                        # SMOTE: a random spot between two rare cases
        d2 = ((rare[:, None] - rare[None])**2).sum(-1)
        np.fill_diagonal(d2, np.inf)
        near = np.argsort(d2, axis=1)[:, :min(SMOTE_K, len(rare) - 1)]
        partner = near[i, rng.integers(near.shape[1], size=need)]
        extra = rare[i] + rng.random((need, 1)) * (rare[partner] - rare[i])
    return common, np.r_[rare, extra], extra


def fit(common, rare):
    """Returns a function: points -> predicted risk."""
    X, y = np.r_[common, rare], np.r_[np.zeros(len(common)), np.ones(len(rare))]
    if MODEL == "neighbours":
        def risk(P, k=15):
            d2 = (P**2).sum(1)[:, None] + (X**2).sum(1) - 2 * P @ X.T
            return y[np.argpartition(d2, k - 1, axis=1)[:, :k]].mean(1)
        return risk

    def features(P):
        a, b = P.T
        return np.c_[np.ones(len(P)), a, b, a**2, b**2, a * b]
    Z, w, ridge = features(X), np.zeros(6), np.diag([1e-3] + [0.1] * 5)
    for _ in range(12):                                          # Newton's method
        p = 1 / (1 + np.exp(-Z @ w))
        H = (Z * np.maximum(p * (1 - p), 1e-6)[:, None]).T @ Z + ridge
        w = w + np.clip(np.linalg.solve(H, Z.T @ (y - p) - ridge @ w), -4, 4)
    return lambda P: 1 / (1 + np.exp(-features(P) @ w))


# --- exact evaluation on a grid, with the real class mix ----------------
g = np.linspace(-4, 4, 129)[:-1] + 1 / 32
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
f0 = np.exp(-(grid**2).sum(1) / 2)
f1 = sum(w / s**2 * np.exp(-((grid - c)**2).sum(1) / (2 * s**2)) for w, c, s in GROUPS)
f0, f1 = f0 / f0.sum(), f1 / f1.sum()


def assess(p):
    levels, where = np.unique(-p, return_inverse=True)           # equal scores are passed together
    found = np.cumsum(np.bincount(where, weights=f1))            # recall, threshold going down
    false_alarms = np.cumsum(np.bincount(where, weights=f0))
    precision = RARE * found / (RARE * found + (1 - RARE) * false_alarms)
    alarm = p > 0.5
    r, f = f1[alarm].sum(), f0[alarm].sum()
    return {"recall": r, "precision": RARE * r / max(RARE * r + (1 - RARE) * f, 1e-12),
            "auc": np.trapezoid(np.r_[0, found], np.r_[0, false_alarms]),
            "risk": p @ (RARE * f1 + (1 - RARE) * f0), "curve": (found, precision)}


# --- compute ------------------------------------------------------------
common, rare = make_data()
common_s, rare_s, extra = resample(common, rare)
odds_factor = (len(rare_s) / len(common_s)) / (len(rare) / len(common))
original = fit(common, rare)(grid)
resampled = fit(common_s, rare_s)(grid) if METHOD != "none" else original
if CORRECT:
    resampled = resampled / (resampled + (1 - resampled) * odds_factor)      # divide the odds by the factor
before, after = assess(original), assess(resampled)

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
a.contourf(g, g, resampled.reshape(128, 128), levels=np.linspace(0, 1, 11), cmap="Oranges", alpha=0.35)
a.contour(g, g, resampled.reshape(128, 128), levels=[0.5], colors="k")
a.scatter(*common_s.T, s=6, alpha=0.5, label=f"common ({len(common_s)})")
if len(extra):
    a.scatter(*extra.T, s=8, color="C3", alpha=0.6, label=f"{'copies' if METHOD == 'over' else 'synthetic'} ({len(extra)})")
a.scatter(*rare.T, s=24, color="C1", edgecolor="white", lw=0.5, label=f"rare ({len(rare)})")
a.grid(False)
a.set(title=f"training data: {METHOD}, line = alarm if risk > 50%", xlim=(-3.9, 3.9), ylim=(-3.2, 3.6))
a.legend(loc="lower right", frameon=True)

for res, color, ls, label in [(before, "0.4", "-", "original data"), (after, "C1", "--", f"resampled ({METHOD})")]:
    b.plot(*res["curve"], color=color, ls=ls, lw=2.2, label=label)
    b.plot(res["recall"], res["precision"], "o", color=color, ms=9)
b.set(title="dots: threshold 0.5", xlabel="recall", ylabel="precision", ylim=(0, 1.02))
b.legend()

print(f"{'':<24}{'original':>10}{'now':>10}")
for key, name in [("recall", "recall"), ("precision", "precision"), ("auc", "ROC AUC"), ("risk", "average predicted risk")]:
    print(f"{name:<24}{before[key]:>10.3f}{after[key]:>10.3f}")
print(f"odds multiplied by {odds_factor:.1f}: same as a threshold of {1 / (1 + odds_factor):.1%} on the original model")
plt.show()
