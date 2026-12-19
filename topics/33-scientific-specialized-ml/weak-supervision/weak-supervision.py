"""Weak supervision: combine rough labelling rules without any true label.

Six rules vote on every review or stay silent. A label model (EM) finds out how reliable each
rule is by comparing the rules with each other; then a normal classifier learns from its labels.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REVIEWS = 1000            # unlabelled reviews
BEST, WEAKEST = 0.92, 0.55   # accuracy of the best and the weakest of the six rules
SPEAKS = 0.5              # how often a rule votes at all
COPIES = 0                # copies of the weakest rule; try 1
SEED = 1
REPEATS = 8
FEATURES, TEST = 20, 3000


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    return np.log(p / (1 - p))


def simulate(n, rng):
    """True labels (-1 or +1), features with a weak signal, and the table of votes (0 = silent)."""
    y = rng.choice([-1, 1], n)
    direction = 1.4 / np.sqrt(FEATURES) * np.where(np.arange(FEATURES) % 2, 1, -1)
    X = np.c_[y[:, None] * direction + rng.normal(size=(n, FEATURES)), np.ones(n)]
    accuracy = np.linspace(WEAKEST, BEST, 6)
    votes = np.where(rng.random((n, 6)) < accuracy, y[:, None], -y[:, None]) * (rng.random((n, 6)) < SPEAKS)
    copies = votes[:, :1] * (rng.random((n, COPIES)) < 0.95)      # they repeat rule 1 nearly always
    return y, X, np.c_[votes, copies]


def label_model(votes, rounds=60):
    """EM: guess the labels, measure the rules against the guess, repeat."""
    accuracy, share = np.full(votes.shape[1], 0.7), 0.5
    for _ in range(rounds):
        p = sigmoid(logit(share) + votes @ logit(accuracy))      # probability that each review is positive
        agrees = np.where(votes > 0, p[:, None], 1 - p[:, None]) * (votes != 0)
        # a weak prior (two imagined votes, 70% right) keeps the sum away from 0 and 1
        accuracy = np.clip((agrees.sum(0) + 1.4) / ((votes != 0).sum(0) + 2), 0.02, 0.98)
        share = np.clip(p.mean(), 0.05, 0.95)
    return accuracy, p


def end_model(X, p):
    """Logistic regression on soft labels; reviews without any vote (p = 0.5) are left out."""
    use = p != 0.5
    X, p, w = X[use], p[use], np.zeros(X.shape[1])
    for _ in range(6):
        q = sigmoid(X @ w)
        hessian = (X * (q * (1 - q))[:, None]).T @ X + 3 * np.eye(X.shape[1])
        w = w - np.linalg.solve(hessian, X.T @ (q - p) + 3 * w)
    return w


def right(p, y):
    """Accuracy of labels; an undecided 0.5 counts as half right."""
    return np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == (y > 0)))


def experiment(n, rng):
    y, X, votes = simulate(n, rng)
    y_new, X_new, _ = simulate(TEST, rng)
    accuracy, p = label_model(votes)
    silent = (votes == 0).all(1)
    p = np.where(silent, 0.5, p)
    majority = (np.sign(votes.sum(1)) + 1) / 2
    end = [np.mean((X_new @ end_model(X, labels) > 0) == (y_new > 0)) for labels in (p, majority, (y + 1) / 2)]
    real = ((votes == y[:, None]).sum(0) / (votes != 0).sum(0))
    return dict(majority=right(majority, y), label_model=right(p, y), end=end[0], end_majority=end[1],
                end_true=end[2], real=real, found=accuracy, votes=votes, y=y, p=p)


# --- compute ------------------------------------------------------------
sizes = [50, 100, 200, 500, 1000, 2000, 5000]
runs = {n: [experiment(n, np.random.default_rng([SEED, n, r])) for r in range(REPEATS)] for n in {*sizes, REVIEWS}}


def average(key, n=REVIEWS):
    return np.mean([r[key] for r in runs[n]], 0)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["votes", "votes"], ["rules", "curve"]], figsize=(10, 6.2), height_ratios=[1, 1.5],
                             layout="constrained")
r = runs[REVIEWS][0]
shown = np.argsort(-r["y"][:60], kind="stable")
table = np.c_[r["votes"], 2 * r["p"] - 1, r["y"]][shown].T
ax["votes"].imshow(table, cmap="PuOr_r", vmin=-1.3, vmax=1.3, aspect="auto", interpolation="nearest")
m = r["votes"].shape[1]
names = [f"rule {j + 1}" if j < 6 else f"copy {j - 5} of rule 1" for j in range(m)]
ax["votes"].set(yticks=range(m + 2), yticklabels=names + ["label model", "true label (hidden)"], xticks=[],
                title="votes on 60 reviews (two colours = the two classes, pale = silent)")
ax["votes"].axhline(m - 0.5, color="k")
ax["votes"].grid(False)
j = np.arange(1, m + 1)
ax["rules"].bar(j - 0.2, average("real"), 0.38, color="C2", label="real (hidden)")
ax["rules"].bar(j + 0.2, average("found"), 0.38, color="C6", label="found by the label model")
ax["rules"].set(title="accuracy of each rule", xlabel="rule", xticks=j, ylim=(0.4, 1.12))
ax["rules"].legend(ncols=2)
for key, color, label in [("majority", "C3", "labels: majority vote"), ("label_model", "C6", "labels: label model"),
                          ("end", "C0", "end model on new reviews"), ("end_true", "0.6", "end model, all labels true")]:
    ax["curve"].semilogx(sizes, [average(key, n) for n in sizes], "o-", color=color, label=label)
ax["curve"].set(title=f"average of {REPEATS} simulations", xlabel="unlabelled reviews", ylabel="accuracy")
ax["curve"].legend()

print("rule                 " + "".join(f"{k:>6}" for k in j))
print("real accuracy        " + "".join(f"{v:6.0%}" for v in average("real")))
print("found without labels " + "".join(f"{v:6.0%}" for v in average("found")))
print(f"labels from majority vote  {average('majority'):.1%} right")
print(f"labels from label model    {average('label_model'):.1%} right")
print(f"end model on new reviews   {average('end'):.1%} right (trained on majority votes: {average('end_majority'):.1%})")
plt.show()
