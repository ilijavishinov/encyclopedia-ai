"""Optimal experimental design: where should you measure?

Plans the runs for fitting a polynomial before any data exist: starts from equally spaced
points, improves them with the exchange algorithm and checks the result with the equivalence theorem.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DEGREE = 2          # model you will fit: 1 = straight line, 2 = quadratic, 3, 4
CRITERION = "D"     # D: all coefficients jointly, A: average coefficient variance, I: prediction variance
N = 12              # number of runs
BEND = 0.0          # extra bend in the truth that the model does not know about (0 to 1)
SEED = 3

NOISE = 0.3
TRUE_COEFFICIENTS = [0.4, 0.9, -0.8, -0.7, 0.5]
P = DEGREE + 1                                        # number of coefficients
places = np.linspace(-1, 1, 81)                       # where measuring is possible
terms = lambda x: np.vander(np.atleast_1d(x), P, increasing=True)     # 1, x, x^2, ...

# what each criterion averages the variance over: the coefficients (A) or the curve on [-1, 1] (I)
powers = np.add.outer(np.arange(P), np.arange(P))
target = np.eye(P) if CRITERION == "A" else np.where(powers % 2 == 0, 1 / (powers + 1), 0)


def information(x, weights=None):
    """Average of f(x) f(x)^T over the runs. The readings y are not needed."""
    F = terms(x)
    weights = np.full(len(F), 1 / len(F)) if weights is None else weights
    return F.T @ (weights[:, None] * F)


def score(M):
    """Quality of a plan: larger is better, on the scale of a sample size."""
    det = np.linalg.det(M)
    if det < 1e-12:
        return 0.0                                    # too few different settings to fit the model
    return det ** (1 / P) if CRITERION == "D" else 1 / np.trace(np.linalg.solve(M, target))


def sensitivity(M, x):
    """How much one more run at x would help. At most 1 everywhere if and only if the plan is optimal."""
    inverse, F = np.linalg.inv(M), terms(x)
    if CRITERION == "D":
        return ((F @ inverse) * F).sum(1) / P         # prediction variance d(x) divided by p
    K = inverse @ target @ inverse
    return ((F @ K) * F).sum(1) / np.trace(inverse @ target)


def best_exchange(x):
    """Try to move every run to every place; return the best plan found (Fedorov's algorithm)."""
    best, best_score = None, score(information(x)) * (1 + 1e-6)
    for old in np.unique(x):
        i = np.flatnonzero(x == old)[0]
        for new in places:
            trial = x.copy()
            trial[i] = new
            if score(information(trial)) > best_score:
                best, best_score = trial, score(information(trial))
    return best


def ideal_score(steps=1500):
    """Best possible score if runs could be split in any proportion (multiplicative algorithm)."""
    w = np.full(len(places), 1 / len(places))
    for _ in range(steps):
        w = w * sensitivity(information(places, w), places) ** (1 if CRITERION == "D" else 0.5)
        w /= w.sum()
    return score(information(places, w))


def truth(x):
    hidden_bend = np.cos(P * np.arccos(np.clip(x, -1, 1)))            # Chebyshev polynomial of degree P
    return terms(x) @ TRUE_COEFFICIENTS[:P] + BEND * hidden_bend


# --- compute ------------------------------------------------------------
equal = np.linspace(-1, 1, N)
plan, swaps = equal, 0
while (better := best_exchange(plan)) is not None:
    plan, swaps = better, swaps + 1
ideal = ideal_score()
noise = NOISE * np.random.default_rng(SEED).normal(size=N)

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), sharex=True, sharey="row", layout="constrained")
x = np.linspace(-1, 1, 201)
for column, (name, runs) in enumerate([("equally spaced", equal), ("optimised plan", plan)]):
    M = information(runs)
    y = truth(runs) + noise
    fit = np.linalg.solve(M, terms(runs).T @ y / N)                   # least squares
    se = NOISE * np.sqrt(((terms(x) @ np.linalg.inv(M)) * terms(x)).sum(1) / N)
    curve, efficiency = terms(x) @ fit, score(M) / ideal

    top, bottom = axes[:, column]
    top.fill_between(x, curve - 2 * se, curve + 2 * se, color="C0", alpha=0.2)
    top.plot(x, curve, "C0", lw=2.2, label="fitted model ± 2 SE")
    top.plot(x, truth(x), "C2--", lw=2, label="truth")
    top.plot(runs, y, "o", color="C1", ms=6, mec="white", label="readings")
    top.set_title(f"{name}: {CRITERION}-efficiency {efficiency:.0%}")

    s = sensitivity(M, x)
    bottom.plot(x, s, "C6", lw=2.2, label="sensitivity")
    bottom.fill_between(x, 1, np.maximum(s, 1), color="C7", alpha=0.25, label="a run here would help most")
    bottom.axhline(1, color="k", ls="--", lw=1.2, label="limit for an optimal plan")
    settings, counts = np.unique(runs.round(3), return_counts=True)
    for setting, count in zip(settings, counts):                      # stack repeated runs
        bottom.plot([setting] * count, -0.1 - 0.1 * np.arange(count), "o", color="C1", ms=5)
    bottom.set(xlabel="setting x")

    print(f"{name}")
    print(f"  {CRITERION}-efficiency            {efficiency:.1%}  "
          f"(worth {efficiency * N:.1f} of {N} optimal runs)")
    print(f"  highest sensitivity     {sensitivity(M, places).max():.2f}")
    print(f"  largest SE of the curve {se.max():.3f}")
    print(f"  largest gap to truth    {abs(curve - truth(x)).max():.2f}")
    if len(settings) <= 8:
        print("  runs                    " + ", ".join(f"{c} at {v:g}" for v, c in zip(settings, counts)))
axes[0, 0].set_ylabel("reading")
axes[1, 0].set_ylabel("sensitivity (dots: planned runs)")
axes[0, 1].legend(loc="lower right")
axes[1, 1].legend(loc="upper center")
print(f"exchanges made            {swaps}")
plt.show()
