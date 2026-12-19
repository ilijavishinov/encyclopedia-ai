"""Imbalanced classification.

Trains the same model on rare-class data with different remedies (class weights,
resampling, SMOTE, focal loss) and compares them with simply moving the threshold.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REMEDY = "SMOTE"   # shown in the pictures: class weights, oversampling, undersampling, SMOTE, focal loss
RARE_SHARE = 0.03  # pi
THRESHOLD = 0.5
NEIGHBOURS = 5     # for SMOTE
GAMMA = 2          # for the focal loss
N = 1000
SEED = 7

rng = np.random.default_rng(SEED)


def rare(n):
    first = rng.uniform(size=n) < 0.65
    return np.where(first[:, None], [0.5, 0.35] + 0.2 * rng.normal(size=(n, 2)),
                    [0.0, 0.6] + rng.normal(size=(n, 2)) * [0.16, 0.14])


def common(n):
    return [-0.2, -0.1] + rng.normal(size=(n, 2)) * [0.42, 0.38]


def phi(X):
    a, b = X.T
    return np.column_stack([np.ones(len(X)), a, b, a**2, a * b, b**2])


def train(X, y, weights=None, gamma=0):
    """Weighted logistic regression by damped Newton steps. gamma > 0 turns the log loss into the focal loss."""
    Z, s = phi(X), np.where(y == 1, 1, -1)
    w = np.ones(len(y)) if weights is None else weights
    ridge = 1e-4 * w.sum()

    def objective(b):
        m = s * (Z @ b)
        return np.sum(w * (1 + np.exp(m)) ** -gamma * np.logaddexp(0, -m)) + ridge / 2 * b @ b

    b = np.zeros(6)
    for _ in range(60):
        m = np.clip(s * (Z @ b), -30, 30)
        q = 1 / (1 + np.exp(m))                                # 1 - probability of the true class
        pull = w * q**gamma * (q + gamma * (1 - q) * np.logaddexp(0, -m))
        curve = w * q**gamma * q * (1 - q) * (1 + gamma) + 1e-9
        step = np.linalg.solve(Z.T @ (Z * curve[:, None]) + ridge * np.eye(6), ridge * b - Z.T @ (s * pull))
        size = 1.0
        while objective(b - size * step) > objective(b) and size > 1e-5:
            size /= 2
        b = b - size * step
        if abs(size * step).max() < 1e-7:
            break
    return b


def smote(P, n_new):
    """New points on the line between a rare point and one of its nearest rare neighbours."""
    distance = ((P[:, None] - P) ** 2).sum(-1)
    neighbours = distance.argsort(axis=1)[:, 1:NEIGHBOURS + 1]
    i = np.arange(n_new) % len(P)
    partner = P[neighbours[i, rng.integers(0, neighbours.shape[1], n_new)]]
    return P[i] + rng.uniform(size=(n_new, 1)) * (partner - P[i])


n1 = round(N * RARE_SHARE)
P, Q = rare(n1), common(N - n1)
X, y = np.vstack([P, Q]), np.r_[np.ones(n1), np.zeros(N - n1)]
extra_needed = len(Q) - n1
synthetic, copies = smote(P, extra_needed), P[rng.integers(0, n1, extra_needed)]
keep = rng.choice(len(Q), n1, replace=False)
ones = np.ones(len(X) + extra_needed)
models = {
    "plain model": train(X, y),
    "class weights": train(X, y, np.where(y == 1, N / (2 * n1), N / (2 * len(Q)))),
    "oversampling": train(np.vstack([X, copies]), np.r_[y, np.ones(extra_needed)]),
    "undersampling": train(np.vstack([P, Q[keep]]), np.r_[np.ones(n1), np.zeros(n1)]),
    "SMOTE": train(np.vstack([X, synthetic]), np.r_[y, np.ones(extra_needed)]),
    "focal loss": train(X, y, gamma=GAMMA),
}

# large test set, weighted back to the natural class ratio
Z1, Z0 = phi(rare(20_000)), phi(common(20_000))


def evaluate(b):
    p1, p0 = np.sort(1 / (1 + np.exp(-Z1 @ b)))[::-1], np.sort(1 / (1 + np.exp(-Z0 @ b)))
    recall = np.arange(1, len(p1) + 1) / len(p1)
    false_alarms = (1 - RARE_SHARE) * (len(p0) - np.searchsorted(p0, p1)) / len(p0)
    precision = RARE_SHARE * recall / (RARE_SHARE * recall + false_alarms)

    def at(t):
        found, wrong = RARE_SHARE * np.mean(p1 > t), (1 - RARE_SHARE) * np.mean(p0 > t)
        return found, RARE_SHARE - found, wrong

    return {"recall": recall, "precision": precision, "at": at,
            "mean": RARE_SHARE * p1.mean() + (1 - RARE_SHARE) * p0.mean()}


results = {name: evaluate(b) for name, b in models.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "plane"], ["curves", "counts"]], figsize=(9, 8),
                             height_ratios=[1.4, 1], layout="constrained")
gx, gy = np.meshgrid(np.linspace(-1.5, 1.3, 200), np.linspace(-1.2, 1.2, 200))
ax["plane"].scatter(*Q.T, s=8, color="C0", label="common class")
if REMEDY == "SMOTE":
    ax["plane"].scatter(*synthetic.T, s=4, color="C3", alpha=0.6, label="synthetic (SMOTE)")
ax["plane"].scatter(*P.T, s=30, color="C1", edgecolor="white", lw=0.5, label="rare class")
for name, color, style in [("plain model", "C6", "--"), (REMEDY, "k", "-")]:
    score = (phi(np.c_[gx.ravel(), gy.ravel()]) @ models[name]).reshape(gx.shape)
    ax["plane"].contour(gx, gy, score, levels=[np.log(THRESHOLD / (1 - THRESHOLD))], colors=color, linestyles=style, linewidths=2)
    ax["plane"].plot([], [], color=color, ls=style, label=f"alarm boundary, {name}")
ax["plane"].set_title(f"{RARE_SHARE:.0%} rare cases, threshold {THRESHOLD}")
ax["plane"].legend(loc="lower left", ncols=2)
for name, r in results.items():
    main = name in ("plain model", REMEDY)
    ax["curves"].plot(r["recall"][200:], r["precision"][200:], color="C6" if name == "plain model" else "k" if main else "0.7",
                      lw=2 if main else 1, ls="--" if name == "plain model" else "-", zorder=2 if main else 1)
for t, marker in [(THRESHOLD, "o"), (RARE_SHARE, "s")]:
    for name, color in [("plain model", "C6"), (REMEDY, "k")]:
        found, _, wrong = results[name]["at"](t)
        if found + wrong > 0 and not (marker == "s" and color == "k"):
            ax["curves"].plot(found / RARE_SHARE, found / (found + wrong), marker, color=color, ms=8)
ax["curves"].set(title="● threshold chosen, ■ plain model at π", xlabel="recall", ylabel="precision", ylim=(0, 1))
groups = [("plain model", "C6", THRESHOLD), (REMEDY, "k", THRESHOLD), ("plain model", "C4", RARE_SHARE)]
for k, (name, color, t) in enumerate(groups):
    bars = ax["counts"].bar(np.arange(3) + 0.27 * (k - 1), 1e4 * np.array(results[name]["at"](t)), 0.26, color=color,
                            label=f"{name}, threshold {t:g}")
    ax["counts"].bar_label(bars, fmt="%.0f", fontsize=8)
ax["counts"].set_xticks(range(3), ["found", "missed", "false alarms"])
ax["counts"].set_title("out of 10,000 new cases")
ax["counts"].legend(loc="upper left")

print(f"{'':<15}{'recall':>8}{'precision':>11}{'avg. precision':>16}{'mean risk':>11}   (true risk {RARE_SHARE:.1%})")
rows = [(name, r, THRESHOLD) for name, r in results.items()] + [("plain, t = π", results["plain model"], RARE_SHARE)]
for name, r, t in rows:
    found, _, wrong = r["at"](t)
    precision = found / (found + wrong) if found + wrong else float("nan")
    print(f"{name:<15}{found / RARE_SHARE:>8.1%}{precision:>11.1%}{r['precision'].mean():>16.3f}{r['mean']:>11.1%}")
plt.show()
