"""Feature selection: filters, wrappers & embedded methods.

Twelve candidate columns, five of them useful. Each method ranks them; a nearest-neighbour
model then shows how good the first m columns of that ranking really are.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "correlation"   # correlation, mutual information, mRMR, forward, backward, lasso
KEEP = 3                 # columns kept
N, N_TEST, K = 360, 1000, 15
SEED = 1

NAMES = ["A", "copy", "B", "U", "P", "Q", "n1", "n2", "n3", "n4", "n5", "n6"]
COLORS = ["C0", "C3", "C0", "C2", "C6", "C6"] + ["0.5"] * 6
D = len(NAMES)
rng = np.random.default_rng(SEED)


def sample(n):
    """A and B act in a straight line, U through its square, P and Q only as a product."""
    X = rng.normal(size=(n, D))
    X[:, 1] = 0.9 * X[:, 0] + 0.44 * X[:, 1]
    logit = 2 * X[:, 0] + 1.6 * X[:, 2] + 1.8 * (X[:, 3]**2 - 1) + 3.2 * X[:, 4] * X[:, 5]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


def vote_share(D2):
    """kNN prediction from a matrix of squared distances (rows: cases to predict)."""
    return y[np.argpartition(D2, K - 1, axis=1)[:, :K]].mean(1)


def cv_error(D2):
    """Leave-one-out: a row must not be its own neighbour."""
    D2 = D2.copy()
    np.fill_diagonal(D2, np.inf)
    return np.mean((vote_share(D2) - y)**2)


def bins(x, b=8):
    return np.argsort(np.argsort(x)) * b // len(x)


def mutual_information(a, b):
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1 / len(a))
    expected = joint.sum(1, keepdims=True) * joint.sum(0)
    used = joint > 0
    return np.sum(joint[used] * np.log2(joint[used] / expected[used]))


def greedy(gain):
    """Repeatedly take the candidate with the largest gain(candidate, chosen so far)."""
    chosen = []
    while len(chosen) < D:
        rest = [j for j in range(D) if j not in chosen]
        chosen.append(max(rest, key=lambda j: gain(j, chosen)))
    return chosen


def lasso_entry():
    """Penalty at which each weight of an L1-penalised logistic regression leaves zero."""
    Z = (X - X.mean(0)) / X.std(0)
    w, b, entry = np.zeros(D), 0.0, np.zeros(D)
    for lam in 0.3 * 0.9**np.arange(51):
        for _ in range(60):       # proximal gradient: a step downhill, then shrink towards zero
            r = 1 / (1 + np.exp(-(Z @ w + b))) - y
            w = w - Z.T @ r / N
            w = np.sign(w) * np.maximum(abs(w) - lam, 0)
            b -= r.mean()
        entry[(w != 0) & (entry == 0)] = lam
    return entry


def rank(method):
    """Returns the order of the columns (best first) and a bar height for each."""
    if method in ("correlation", "mutual information", "lasso"):
        score = {"correlation": lambda: [abs(np.corrcoef(x, y)[0, 1]) for x in X.T],
                 "mutual information": lambda: [mutual_information(bins(x), y) for x in X.T],
                 "lasso": lasso_entry}[method]()
        return list(np.argsort(-np.array(score), kind="stable")), np.array(score)
    if method == "mRMR":
        B = [bins(x) for x in X.T]
        relevance = [mutual_information(b, y) for b in B]
        order = greedy(lambda j, S: relevance[j] - (np.mean([mutual_information(B[j], B[s]) for s in S]) if S else 0))
    elif method == "forward":
        order = greedy(lambda j, S: -cv_error(dist[S + [j]].sum(0)))
    else:                         # backward: drop the column that is missed least
        order, left = [], list(range(D))
        while len(left) > 1:
            worst = min(left, key=lambda j: cv_error(dist[[c for c in left if c != j]].sum(0)))
            left.remove(worst)
            order.insert(0, worst)
        order.insert(0, left[0])
    score = np.empty(D)
    score[order] = np.arange(D, 0, -1)
    return order, score


# --- compute ------------------------------------------------------------
X, y = sample(N)
X_test, y_test = sample(N_TEST)
dist = np.array([(x[:, None] - x[None])**2 for x in X.T], dtype=np.float32)     # one matrix per column
dist_test = np.array([(u[:, None] - x[None])**2 for u, x in zip(X_test.T, X.T)], dtype=np.float32)


def accuracy(order):
    return [np.mean((vote_share(dist_test[order[:m]].sum(0)) > 0.5) == y_test) for m in range(1, D + 1)]


order, score = rank(METHOD)
acc = accuracy(order)

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained")
bars = a.bar(NAMES, score, 0.7, color=COLORS)
for j, bar in enumerate(bars):
    bar.set_alpha(1 if j in order[:KEEP] else 0.3)
a.bar_label(bars, [order.index(j) + 1 for j in range(D)], padding=2)
a.set(title=f"{METHOD}: ranking of the columns (solid = kept)", ylabel="score")

m = np.arange(1, D + 1)
b.plot(m, acc, lw=2.5, label=METHOD)
if METHOD != "backward":
    b.plot(m, accuracy(rank("backward")[0]), "--", color="C7", lw=1.5, label="backward elimination, for comparison")
b.axvline(KEEP, color="k", ls=":", lw=1)
b.set(title="accuracy on new data with the first m columns", xlabel="columns kept", xticks=m)
b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
b.legend()

kept = [NAMES[j] for j in order[:KEEP]]
print(f"method               {METHOD}")
print(f"ranking              {' '.join(NAMES[j] for j in order)}")
print(f"kept                 {', '.join(kept)}  ({len(set(kept) & set('ABUPQ'))} of 5 useful columns)")
print(f"accuracy, new data   {acc[KEEP - 1]:.1%}   (all 12 columns: {acc[-1]:.1%})")
print(f"best number to keep  {np.argmax(acc) + 1}  ({max(acc):.1%})")
plt.show()
