"""Data leakage: how the answer sneaks into training.

Simulates many small studies with and without a leak and compares the accuracy they report
with what the leaky model achieves on new cases.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LEAK = "selection"      # selection, patients, future, scaling
ROWS = 60
COLUMNS = 500           # selection: columns to choose the best 10 from
ROWS_PER_PATIENT = 4    # patients: repeated measurements of the same person
FUTURE = 0.95           # future: how well the after-the-fact column knows the answer
STUDIES, FOLDS, NEW, BEST = 40, 5, 200, 10
SEED = 1


def effects(X, y):
    """Per column: standardised difference between the classes, weight, and midpoint."""
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    var = np.maximum((y == 0).mean() * X[y == 0].var(0) + (y == 1).mean() * X[y == 1].var(0), 1e-9)
    return (m1 - m0) / np.sqrt(var), (m1 - m0) / var, (m0 + m1) / 2


def best_columns(X, y):
    return np.argsort(-abs(effects(X, y)[0]))[:BEST]


def centroid_model(X, y, columns):
    """Which class centre is closer? (per-column variances)"""
    _, w, mid = effects(X, y)
    return lambda A: ((A[:, columns] - mid[columns]) @ w[columns] > 0).astype(int)


def neighbour_model(X, y, k):
    def predict(A):
        d2 = ((A[:, None] - X[None])**2).sum(-1)
        return (y[np.argpartition(d2, k - 1, axis=1)[:, :k]].mean(1) > 0.5).astype(int)
    return predict


def cross_validate(X, y, fold, fit):
    correct = np.zeros(len(y))
    for f in np.unique(fold):
        held_out = fold == f
        correct[held_out] = fit(X[~held_out], y[~held_out])(X[held_out]) == y[held_out]
    return correct.mean()


def study(rng):
    """Returns (score with the leak, honest score, leaky model on new cases)."""
    fold = rng.permutation(np.arange(ROWS) % FOLDS)
    y, y_new = rng.integers(2, size=ROWS), rng.integers(2, size=NEW)

    if LEAK == "selection":                 # nothing here predicts y
        X, X_new = rng.normal(size=(ROWS, COLUMNS)), rng.normal(size=(NEW, COLUMNS))
        chosen = best_columns(X, y)         # <- the leak: all rows vote, held-out rows included
        def leaky(A, b):
            return centroid_model(A, b, chosen)
        def honest(A, b):
            return centroid_model(A, b, best_columns(A, b))
        fold_honest = fold

    elif LEAK == "patients":                # the label belongs to the patient, the features do not predict it
        patient = np.arange(ROWS) // ROWS_PER_PATIENT
        people = patient.max() + 1
        y = rng.integers(2, size=people)[patient]
        X = rng.normal(size=(people, 10))[patient] + 0.4 * rng.normal(size=(ROWS, 10))
        X_new = rng.normal(size=(NEW, 10))
        def leaky(A, b):
            return neighbour_model(A, b, 1)
        honest = leaky
        fold_honest = rng.permutation(np.arange(people) % FOLDS)[patient]   # whole patients per fold

    elif LEAK == "future":                  # four weak columns and one that is filled in afterwards
        def columns(y):
            return rng.normal(size=(len(y), 5)) + np.where(y == 1, 0.28, -0.28)[:, None]
        X, X_new = columns(y), columns(y_new)
        X[:, 4] = np.where(rng.random(ROWS) < FUTURE, y, 1 - y)
        X_new[:, 4] = 0                     # in real use the column is still empty
        def leaky(A, b):
            return centroid_model(A, b, np.arange(5))
        def honest(A, b):
            return centroid_model(A, b, np.arange(4))
        fold_honest = fold

    else:                                   # scaling: mean and SD from all rows or from the training rows
        units = np.array([1, 10, 100, 0.1, 5, 50])
        def columns(y):
            return units * (rng.normal(size=(len(y), 6)) + np.where(y == 1, 0.4, -0.4)[:, None])
        X, X_new = columns(y), columns(y_new)
        def scaled_model(A, b, m, s):
            model = neighbour_model((A - m) / s, b, 7)
            return lambda new: model((new - m) / s)
        def leaky(A, b):
            return scaled_model(A, b, X.mean(0), X.std(0))
        def honest(A, b):
            return scaled_model(A, b, A.mean(0), A.std(0))
        fold_honest = fold

    return (cross_validate(X, y, fold, leaky), cross_validate(X, y, fold_honest, honest),
            np.mean(leaky(X, y)(X_new) == y_new))


# --- compute and draw ---------------------------------------------------
results = np.array([study(np.random.default_rng(SEED + i)) for i in range(STUDIES)])
leaky, honest, real = results.T

fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
bins = np.linspace(0.2, 1.0001, 33)
ax.hist(honest, bins, color="C2", alpha=0.6, label="reported without the leak")
ax.hist(leaky, bins, color="C7", alpha=0.6, label="reported with the leak")
ax.axvline(real.mean(), color="k", lw=2.5, label="leaky model on new cases (average)")
ax.set(title=f"{STUDIES} simulated studies, leak: {LEAK}", xlabel="reported accuracy", ylabel="studies")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend()

print(f"leak: {LEAK}, {ROWS} rows")
print(f"reported, with the leak    {leaky.mean():.1%}")
print(f"reported, honest           {honest.mean():.1%}")
print(f"leaky model on new cases   {real.mean():.1%}")
plt.show()
