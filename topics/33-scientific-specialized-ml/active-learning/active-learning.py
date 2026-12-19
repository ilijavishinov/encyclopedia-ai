"""Active learning: which points are worth a label?

A model with few labels chooses the next point to ask about. Five ways to choose are
compared on many simulated data sets, including one with a hidden island of the other class.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "curve"            # curve, overlap (labels near the border are partly chance), island
SHOW = "uncertain"        # random, uncertain, committee, farthest, half (random and uncertain in turn)
LABELS = 25               # labels in the picture on the left
SEED = 1
REPEATS = 12              # data sets behind each average curve (for the island use 100 or more)
POOL, TEST, START, MOST, MEMBERS = 400, 1500, 6, 60, 7
STRATEGIES = {"random": "C3", "uncertain": "C0", "committee": "C6", "farthest": "C2", "half": "C4"}


def border(x):
    return 0.35 * np.sin(3 * x) + 0.1


def in_island(P):
    return np.hypot(P[:, 0] - 0.6, P[:, 1] + 0.7) < 0.27


def make_data(n, rng):
    P = rng.uniform(-1, 1, (n, 2))
    chance = (P[:, 1] > border(P[:, 0])).astype(float)
    if DATA == "overlap":
        chance = 1 / (1 + np.exp(-5 * (P[:, 1] - border(P[:, 0]))))
    if DATA == "island":
        chance[in_island(P)] = 1
    return P, (rng.random(n) < chance).astype(int)


def terms(P):
    """All products x^a * y^b up to degree 4."""
    return np.stack([P[:, 0]**a * P[:, 1]**b for a in range(5) for b in range(5 - a)], 1)


def fit(F, y):
    """Logistic regression with a small penalty, by damped Newton steps."""
    w, penalty = np.zeros(F.shape[1]), np.r_[0.002, np.full(F.shape[1] - 1, 0.02)]
    for _ in range(7):
        p = probability(w, F)
        H = (F * np.maximum(1e-3, p * (1 - p))[:, None]).T @ F + np.diag(penalty)
        step = np.linalg.solve(H, F.T @ (p - y) + penalty * w)
        w = w - step * min(1, 6 / abs(step).max())
    return w


def probability(w, F):
    return 1 / (1 + np.exp(-np.clip(F @ w, -40, 40)))


def entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def usefulness(strategy, P, F, y, labelled, w, rng):
    """One score per pool point: how much would we like to know its label?"""
    if strategy == "half":
        strategy = "random" if len(labelled) % 2 else "uncertain"
    if strategy == "uncertain":                      # closest to fifty-fifty
        return -abs(probability(w, F) - 0.5)
    if strategy == "farthest":                       # far from everything labelled so far
        return ((P[:, None] - P[labelled][None])**2).sum(-1).min(1)
    if strategy == "committee":                      # members disagree although each is sure
        votes = []
        while len(votes) < MEMBERS:
            i = rng.choice(labelled, len(labelled))
            if y[i].min() != y[i].max():
                votes.append(probability(fit(F[i], y[i]), F))
        return entropy(np.mean(votes, 0)) - np.mean(entropy(np.array(votes)), 0)
    return rng.random(len(P))


def active_learning(strategy, seed, most=MOST):
    rng = np.random.default_rng(seed)
    P, y = make_data(POOL, rng)
    P_test, y_test = make_data(TEST, rng)
    F, F_test = terms(P), terms(P_test)
    labelled = list(rng.permutation(POOL)[:START])
    while y[labelled].min() == y[labelled].max():    # the first labels must contain both classes
        labelled = list(rng.permutation(POOL)[:START])
    accuracy = []
    while True:
        w = fit(F[labelled], y[labelled])
        right = (probability(w, F_test) > 0.5) == y_test
        accuracy.append(right.mean())
        if len(labelled) == most:
            break
        score = usefulness(strategy, P, F, y, labelled, w, rng)
        score[labelled] = -np.inf
        labelled.append(int(np.argmax(score)))
    found = right[in_island(P_test)].mean() > 0.5    # most of the island is classified correctly
    asked = in_island(P[labelled[START:]]).any()
    return accuracy, (found, asked), (P, y, labelled, w)


# --- compute ------------------------------------------------------------
results = {s: [active_learning(s, [SEED, r]) for r in range(REPEATS)] for s in STRATEGIES}
curves = {s: np.mean([r[0] for r in runs], 0) for s, runs in results.items()}
P, y, labelled, w = active_learning(SHOW, [SEED, 0], LABELS)[2]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
g = np.linspace(-1, 1, 150)
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
left.imshow(probability(w, terms(grid)).reshape(150, 150), origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r",
            vmin=-0.3, vmax=1.3, alpha=0.45, aspect="auto")
left.contour(g, g, (terms(grid) @ w).reshape(150, 150), levels=[0], colors="k")
left.plot(g, border(g), "--", color="0.4", label="true border")
if DATA == "island":
    left.add_patch(plt.Circle((0.6, -0.7), 0.27, fill=False, ls="--", color="0.4"))
left.plot(*P.T, ".", ms=3, color="0.5", label="not labelled")
for c, color in [(0, "C0"), (1, "C1")]:
    mine = [i for i in labelled if y[i] == c]
    left.plot(*P[mine].T, "o", color=color, mec="white", label=f"labelled: class {'AB'[c]}")
left.set(title=f"{SHOW}: {LABELS} labels", xlim=(-1, 1), ylim=(-1, 1), xlabel="feature 1", ylabel="feature 2")
left.grid(False)
left.legend(loc="upper left", fontsize=7.5, frameon=True)
labels = np.arange(START, MOST + 1)
for s, color in STRATEGIES.items():
    right.plot(labels, curves[s], color=color, label=s)
right.set(title=f"average of {REPEATS} data sets", xlabel="labels bought", ylabel="test accuracy")
right.legend()

print("test accuracy with    " + "".join(f"{n:>7}" for n in (10, 25, 60)) + "  labels")
for s in STRATEGIES:
    line = f"{s:<22}" + "".join(f"{curves[s][n - START]:7.1%}" for n in (10, 25, 60))
    if DATA == "island":
        found, asked = np.mean([r[1] for r in results[s]], 0)
        line += f"   island learned in {found:.0%}, ever asked about in {asked:.0%} of the runs"
    print(line)
match = labels[np.argmax(curves["uncertain"] >= curves["random"][-1])]
print(f"'uncertain' needs {match} labels to match {MOST} random ones")
plt.show()
