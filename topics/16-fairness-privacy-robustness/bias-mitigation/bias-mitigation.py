"""Bias mitigation: before, during and after training.

Simulates hiring data with unfair past decisions and repairs the resulting model in three places:
reweighing the rows, training against an adversary, and one threshold per group.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PAST_BIAS = 1.5        # extra skill that past recruiters demanded from group B
CV_ADVANTAGE = 1.5     # how much the CV points favour group A (the proxy)
SKILL_GAP = 0.0        # real difference in skill, A minus B
REPAIR = "reweighing"  # shown in the left plot: reweighing, adversarial, thresholds
N_TRAIN, N_TEST = 1600, 20000
MAX_LAMBDA = 8         # adversary's strength at 100%
SEED = 1

rng = np.random.default_rng(SEED)
strengths = np.linspace(0, 1, 11)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def applicants(n):
    """Returns inputs [1, test score, CV points], group (1 = B), past decision and true qualification."""
    b = (rng.random(n) < 0.4).astype(int)
    skill = rng.normal(size=n) - SKILL_GAP * b
    test_score = skill + 0.6 * rng.normal(size=n)
    cv_points = 0.7 * skill + CV_ADVANTAGE * (0.5 - b) + 0.7 * rng.normal(size=n)
    hired = skill - PAST_BIAS * b + 0.3 * rng.normal(size=n) > 0
    return np.c_[np.ones(n), test_score, cv_points], b, hired.astype(int), (skill > 0).astype(int)


def newton_step(X, y, w, beta, ridge=1e-3):
    """One step of weighted logistic regression."""
    p = sigmoid(X @ beta)
    H = (X * (w * p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
    return beta + np.linalg.solve(H, X.T @ (w * (y - p)))


def fit(X, y, w):
    beta = np.zeros(X.shape[1])
    for _ in range(10):
        beta = newton_step(X, y, w, beta)
    return beta


def reweighing(group, y):
    """P(group) P(label) / P(group and label): makes the two independent in the weighted data."""
    w = np.empty(len(y))
    for g in (0, 1):
        for label in (0, 1):
            cell = (group == g) & (y == label)
            w[cell] = np.mean(group == g) * np.mean(y == label) / np.mean(cell)
    return w


def adversarial(X, group, y, lam, beta, steps=40):
    """Lower the label loss and raise the loss of an adversary who guesses the group from the score."""
    adversary = np.zeros(2)
    for _ in range(steps):
        score = np.c_[np.ones(len(X)), X @ beta]
        for _ in range(2):            # the adversary answers with (nearly) its best guess
            adversary = newton_step(score, group, np.ones(len(X)), adversary, ridge=1e-4 * len(X))
        label_error = sigmoid(X @ beta) - y
        group_error = (sigmoid(score @ adversary) - group) * adversary[1]
        beta = beta - 0.5 * X.T @ (label_error - lam * group_error) / len(X)
    return beta


# --- train --------------------------------------------------------------
X, group, hired, _ = applicants(N_TRAIN)
X_new, group_new, hired_new, skilled_new = applicants(N_TEST)

plain = fit(X, hired, np.ones(N_TRAIN))
weights = reweighing(group, hired)
score = X @ plain
rate = np.array([np.mean(score[group == g] > 0) for g in (0, 1)])

models = {"reweighing": [], "adversarial": [], "thresholds": []}   # (weights, threshold per group)
beta = plain
for s in strengths:
    models["reweighing"].append((fit(X, hired, 1 + s * (weights - 1)), np.zeros(2)))
    beta = adversarial(X, group, hired, MAX_LAMBDA * s**2, beta) if s > 0 else plain
    models["adversarial"].append((beta, np.zeros(2)))
    target = rate + s * (np.mean(score > 0) - rate)                # move both rates towards the average
    cut = [np.quantile(score[group == g], 1 - target[g]) for g in (0, 1)]
    models["thresholds"].append((plain, np.array(cut) if s > 0 else np.zeros(2)))


def measure(beta, cut):
    """Hiring rate of A and of B, accuracy against true skill, accuracy against past decisions."""
    yes = X_new @ beta > cut[group_new]
    by_group = [yes[group_new == g].mean() for g in (0, 1)]
    return [*by_group, np.mean(yes == skilled_new), np.mean(yes == hired_new)]


results = {name: np.array([measure(*m) for m in path]) for name, path in models.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["people", "skill"], ["people", "past"]], figsize=(10, 5.4),
                             width_ratios=[1.25, 1], layout="constrained")
for g in (0, 1):
    for skilled in (0, 1):
        i = np.flatnonzero((group_new[:450] == g) & (skilled_new[:450] == skilled))
        name = f"group {'AB'[g]}, {'qualified' if skilled else 'not qualified'}"
        ax["people"].scatter(X_new[i, 1], X_new[i, 2], s=20, alpha=0.8, label=name,
                             edgecolor=f"C{g}", facecolor=f"C{g}" if skilled else "none")
x = np.linspace(-3.6, 3.6, 400)


def border(b, cut):
    y = (cut - b[0] - b[1] * x) / b[2]
    return np.where(y < 3.2, y, np.nan)      # keep the legend free



ax["people"].plot(x, border(plain, 0), "--", color="0.4", lw=2, label="ordinary model")
beta, cut = models[REPAIR][-1]
if REPAIR == "thresholds":
    for g in (0, 1):
        ax["people"].plot(x, border(beta, cut[g]), color=f"C{g}", lw=3, label=f"cut-off for {'AB'[g]}")
else:
    ax["people"].plot(x, border(beta, 0), "k", lw=3, label=f"after {REPAIR}")
ax["people"].set(title="hired = above the line", xlabel="test score", ylabel="CV points",
                 xlim=(-3.6, 3.6), ylim=(-3.4, 5))
ax["people"].legend(loc="upper left", ncols=2)

for key, column, title in [("skill", 2, "accuracy against TRUE skill"),
                           ("past", 3, "accuracy against PAST decisions")]:
    for (name, r), color in zip(results.items(), ["C2", "C6", "C4"]):
        ax[key].plot(100 * (r[:, 0] - r[:, 1]), 100 * r[:, column], "o-", ms=3.5, color=color, label=name)
    ax[key].plot(100 * (r[0, 0] - r[0, 1]), 100 * r[0, column], "o", color="0.4", ms=9,
                 label="ordinary model")
    ax[key].axvline(0, color="0.6", lw=1, ls=":")
    ax[key].set(title=title, xlabel="hiring gap A − B (points)", ylabel="%")
ax["skill"].legend(fontsize=8)

print(f"{'':<16}hired A   hired B   gap   true skill   past decisions")
for name, r in [("ordinary model", results["reweighing"][0])] + [(k, v[-1]) for k, v in results.items()]:
    print(f"{name:<16}{r[0]:>6.0%}{r[1]:>10.0%}{100 * (r[0] - r[1]):>7.0f}{r[2]:>11.1%}{r[3]:>15.1%}")
past_hire = [weights[(group == g) & (hired == 1)][0] for g in (0, 1)]
print(f"weight of a past hire: {past_hire[0]:.2f} for A, {past_hire[1]:.2f} for B")
plt.show()
