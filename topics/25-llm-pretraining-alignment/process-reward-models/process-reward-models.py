"""Process reward models.

Trains an outcome reward model (final answers only) and two process reward
models (labels for every step) on simulated solutions, and lets each choose
the best of N solutions.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING_SOLUTIONS = 100
STEP_ERROR = 0.2           # chance that a step goes wrong
LUCK = 0.15                # right final answer despite an error
CONTINUATIONS = 4          # automatic labels: continuations sampled from every step
SUCCESS = "answer"         # answer (final answer right), reasoning (every step right)
SEED = 8

STEPS, FEATURES, HINT = 8, 6, 1.5
PROBLEMS, N_MAX, TRAINING_SETS = 250, 64, 6
rng = np.random.default_rng(SEED)
direction = rng.normal(size=FEATURES)
direction /= np.linalg.norm(direction)          # hidden direction of "this step looks right"


def write_solutions(n):
    """Step features (n, STEPS, FEATURES), index of the first error (STEPS = none), final answer right?"""
    wrong = rng.random((n, STEPS)) < STEP_ERROR
    first_error = np.where(wrong.any(1), wrong.argmax(1), STEPS)
    sign = np.where(np.arange(STEPS) == first_error[:, None], -HINT, HINT)
    X = sign[..., None] * direction + rng.normal(size=(n, STEPS, FEATURES))
    return X, first_error, (first_error == STEPS) | (rng.random(n) < LUCK)


def logistic_regression(X, y):
    X, w = np.c_[X, np.ones(len(X))], np.zeros(X.shape[1] + 1)
    for _ in range(6):                           # Newton's method with a small ridge penalty
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.eye(len(w)), X.T @ (p - y) + w)
    return w


def automatic_labels(first_error):
    """Mark the first step after which the share of successful continuations drops by more than half."""
    t = np.arange(-1, STEPS)
    still_right = t < first_error[:, None]
    chance = np.where(still_right, (1 - STEP_ERROR) ** (STEPS - 1 - t) * (1 - LUCK) + LUCK, LUCK)
    share = rng.binomial(CONTINUATIONS, chance) / CONTINUATIONS
    drop = share[:, 1:] < 0.5 * share[:, :-1]
    return np.where(drop.any(1), drop.argmax(1), STEPS)


def train_step_model(X, first_error):
    """Process reward model: every step up to the first error is one training example."""
    t = np.arange(STEPS)
    used = t <= first_error[:, None]
    return logistic_regression(X[used], (t < first_error[:, None])[used])


def step_scores(w, X):
    return X @ w[:-1] + w[-1]


# --- compute ------------------------------------------------------------
X_test, err_test, ok_test = write_solutions(PROBLEMS * N_MAX)
good = (ok_test if SUCCESS == "answer" else err_test == STEPS).reshape(PROBLEMS, N_MAX)
ns = 2 ** np.arange(7)
curves = {"PRM, human step labels": [], "PRM, automatic labels": [], "ORM, final answers only": []}
for _ in range(TRAINING_SETS):
    X, err, ok = write_solutions(TRAINING_SOLUTIONS)
    prm = train_step_model(X, err)
    auto = train_step_model(X, automatic_labels(err))
    orm = logistic_regression(X.mean(1), ok)     # sees the solution only as a whole
    # log of the product of step probabilities
    scores = [-np.logaddexp(0, -step_scores(prm, X_test)).sum(1),
              -np.logaddexp(0, -step_scores(auto, X_test)).sum(1),
              step_scores(orm, X_test.mean(1))]
    for name, s in zip(curves, scores):
        s = s.reshape(PROBLEMS, N_MAX)
        curves[name].append([good[np.arange(PROBLEMS), s[:, :n].argmax(1)].mean() for n in ns])
curves = {name: np.mean(c, axis=0) for name, c in curves.items()}
perfect = [good[:, :n].any(1).mean() for n in ns]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8.5), layout="constrained")
p = 1 / (1 + np.exp(-step_scores(prm, X_test[:12])))
top.imshow(p, cmap="RdBu", vmin=0, vmax=1, aspect="auto", alpha=0.8)
best_prm, best_orm = scores[0][:12].argmax(), scores[2][:12].argmax()
for i in range(12):
    if err_test[i] < STEPS:
        top.text(err_test[i], i, "✗", ha="center", va="center", weight="bold", fontsize=13)
    verdict = "wrong" if not ok_test[i] else "right" if err_test[i] == STEPS else "lucky"
    picks = [name for name, b in [("PRM", best_prm), ("ORM", best_orm)] if b == i]
    top.text(STEPS - 0.35, i, verdict + (f"   <- pick of {' and '.join(picks)}" if picks else ""),
             va="center")
top.set(title="12 solutions: trust of the PRM (blue = looks right), ✗ = first real mistake",
        xlim=(-0.5, STEPS + 1.9),
        xticks=range(STEPS), xticklabels=range(1, STEPS + 1), xlabel="step", ylabel="solution", yticks=[])
top.grid(False)

for (name, c), color in zip(curves.items(), ["C0", "C2", "C1"]):
    bottom.plot(ns, c, "o-", color=color, label=name)
bottom.plot(ns, perfect, "k--", lw=1.2, label="perfect judge")
bottom.set_xscale("log", base=2)
bottom.set(title="final answer is right" if SUCCESS == "answer" else "every step is right", ylim=(0, 1.03),
           xlabel="N: solutions to choose from", ylabel="success rate", xticks=ns, xticklabels=ns)
bottom.legend()

print(f"one solution, no choice      {good.mean():.0%}")
for name, c in curves.items():
    print(f"best of 16, {name:<24} {c[4]:.0%}     best of 64: {c[6]:.0%}")
plt.show()
