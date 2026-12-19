"""Heterogeneous graph networks: one matrix for everybody, per relation, or per node type?

Simulates papers with eight kinds of neighbours and predicts the research field.
Compares ignoring the types, R-GCN (one matrix per relation), and one translator
per node type times one importance per relation (the idea behind HAN and HGT).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LABELS = 96           # labelled papers for the bar chart: 6, 12, 24, 48, 96, 192 or 384
NOISE = 1.5           # noise on all features
OWN_LANGUAGE = True   # features of authors and venues are rotated: the same number means something else
SWITCHED_OFF = []     # e.g. ["same session", "same publisher"]
WORLDS = 8
SEED = 11

FIELDS, DIM, DEGREE, RIDGE = 3, 6, 2, 10
SIZES, N_TEST = [6, 12, 24, 48, 96, 192, 384], 600
TYPES = ["paper", "author", "venue"]
RELATIONS = {         # name: (type of the neighbour, how often it is from the same field)
    "first author": ("author", 0.9), "last author": ("author", 0.8), "middle author": ("author", 0.55),
    "cites": ("paper", 0.75), "cited by": ("paper", 0.6), "same session": ("paper", 1 / 3),
    "venue": ("venue", 0.7), "same publisher": ("venue", 1 / 3)}
USED = [r for r in RELATIONS if r not in SWITCHED_OFF]


def make_world(rng):
    """Own features X, the averaged neighbours of every relation, and the field y of each paper."""
    n = SIZES[-1] + N_TEST
    centre = rng.normal(size=(FIELDS, DIM))
    centre -= centre.mean(0)
    centre *= 1.5 / np.linalg.norm(centre, axis=1, keepdims=True)
    language = {t: np.linalg.qr(rng.normal(size=(DIM, DIM)))[0] if OWN_LANGUAGE and t != "paper" else np.eye(DIM)
                for t in TYPES}
    y = rng.integers(0, FIELDS, n)
    X = centre[y] + rng.normal(0, NOISE, (n, DIM))
    messages = {}
    for name, (kind, same) in RELATIONS.items():
        copy = (same - 1 / FIELDS) / (1 - 1 / FIELDS)       # copy the field, otherwise draw one at random
        field = np.where(rng.uniform(size=(n, DEGREE)) < copy, y[:, None], rng.integers(0, FIELDS, (n, DEGREE)))
        features = (centre[field] + rng.normal(0, NOISE, (n, DEGREE, DIM))) @ language[kind]
        messages[name] = features.mean(1)
    return X, messages, y


def ridge(F, Y):
    """Least squares with a penalty on the weights. Returns weights and a prediction function."""
    mean_F, mean_Y = F.mean(0), Y.mean(0)
    C = F - mean_F
    W = np.linalg.solve(C.T @ C + RIDGE * np.eye(F.shape[1]), C.T @ (Y - mean_Y))
    return W, lambda G: (G - mean_F) @ W + mean_Y


def fit_typed(X, M, Y):
    """Alternate: translators for fixed importances, then importances for fixed translators."""
    beta = {r: 1.0 for r in USED}

    def features(X, M):
        mixed = [sum((beta[r] * M[r] for r in USED if RELATIONS[r][0] == t), np.zeros_like(X)) for t in TYPES]
        return np.hstack([X, *mixed])

    for _ in range(3):
        W, _ = ridge(features(X, M), Y)
        translator = {t: W[DIM * (i + 1):DIM * (i + 2)] for i, t in enumerate(TYPES)}
        left = (Y - Y.mean(0)) - (X - X.mean(0)) @ W[:DIM]
        S = np.stack([((M[r] - M[r].mean(0)) @ translator[RELATIONS[r][0]]).ravel() for r in USED], 1)
        G = S.T @ S
        new = np.linalg.solve(G + (0.05 * np.trace(G) / len(USED) + 1e-9) * np.eye(len(USED)), S.T @ left.ravel())
        for t in TYPES:                                     # largest importance within a type = 1
            mine = [i for i, r in enumerate(USED) if RELATIONS[r][0] == t]
            for i in mine:
                beta[USED[i]] = new[i] / max(abs(new[mine]).max(), 1e-9)
    W, predict = ridge(features(X, M), Y)
    weights = {r: beta[r] * W[DIM * (TYPES.index(RELATIONS[r][0]) + 1):][:DIM] for r in USED}
    return weights, lambda X, M: predict(features(X, M))


# --- all networks, all label counts -------------------------------------
NAMES = ["own features only", "ignore the types", "one matrix per relation (R-GCN)", "one translator per type (HAN/HGT idea)"]
accuracy = np.zeros((4, len(SIZES), WORLDS))
influence = {r: [] for r in USED}
for w in range(WORLDS):
    X, M, y = make_world(np.random.default_rng([SEED, w]))
    test = slice(SIZES[-1], None)
    inputs = [X, np.hstack([X, np.mean([M[r] for r in USED], 0)]), np.hstack([X] + [M[r] for r in USED])]
    for s, n in enumerate(SIZES):
        Y = np.eye(FIELDS)[y[:n]]
        for k, F in enumerate(inputs):
            accuracy[k, s, w] = np.mean(ridge(F[:n], Y)[1](F[test]).argmax(1) == y[test])
        weights, predict = fit_typed(X[:n], {r: M[r][:n] for r in USED}, Y)
        accuracy[3, s, w] = np.mean(predict(X[test], {r: M[r][test] for r in USED}).argmax(1) == y[test])
        if n == LABELS:
            for r in USED:                                  # how strongly does this relation move the scores?
                influence[r].append(np.sqrt(np.mean((M[r][test] @ weights[r]) ** 2)))
mean = accuracy.mean(2)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=[1, 1.25], layout="constrained")
size = np.array([np.mean(influence[r]) for r in USED])
size /= size.max()
color = {"paper": "C0", "author": "C1", "venue": "C6"}
left.barh(range(len(USED)), size, color=[color[RELATIONS[r][0]] for r in USED])
truth = [(RELATIONS[r][1] - 1 / 3) / (0.9 - 1 / 3) for r in USED]     # 0 = chance level, 1 = the best relation
left.plot(truth, range(len(USED)), "kD", ms=5, label="true usefulness (rescaled)")
left.set_yticks(range(len(USED)), [f"{r} ({RELATIONS[r][1]:.0%})" for r in USED])
left.invert_yaxis()
left.set(title=f"learned influence with {LABELS} labels", xlabel="relative to the largest")
left.legend(loc="lower right")
for k, (c, style) in enumerate([("k", "--"), ("C2", "-"), ("C3", "-"), ("C7", "-")]):
    right.plot(SIZES, mean[k], style, color=c, marker="o", ms=4, label=NAMES[k])
right.axvline(LABELS, color="0.6", lw=1)
right.set_xscale("log", base=2)
right.set_xticks(SIZES, SIZES)
right.set(title="test accuracy", xlabel="labelled papers", ylabel="accuracy")
right.legend()

print(f"{'labelled papers':<40}" + "".join(f"{n:>7}" for n in SIZES))
for name, row in zip(NAMES, mean):
    print(f"{name:<40}" + "".join(f"{v:>7.1%}" for v in row))
print("influence: " + ", ".join(f"{r} {v:.2f}" for r, v in zip(USED, size)))
plt.show()
