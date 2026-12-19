"""Inverse probability weighting & doubly robust estimators.

Runs the same study many times and compares four estimators of the average
effect when the outcome model, the propensity model, or both are wrong.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OUTCOME_MODEL = "correct"     # "correct" (has the x² term) or "wrong" (straight lines)
PROPENSITY_MODEL = "correct"  # "correct" (has the x² term) or "wrong" (x only)
STRENGTH = 1.0                # how strongly x drives treatment
CLIP = 0.0                    # keep fitted propensities inside [CLIP, 1 - CLIP]
N = 500
REPEATS = 1500
SEED = 1

TRUE_ATE = 1.0


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def true_propensity(x):
    return sigmoid(STRENGTH * (0.5 * x - 0.7 * (x**2 - 4 / 3)))


def true_mean(x, t):
    return x + 1.2 * (x**2 - 4 / 3) + t * (1 + 0.5 * x)  # the effect averages to 1 over x


def features(x, model):
    columns = [np.ones_like(x), x] + ([x**2 - 4 / 3] if model == "correct" else [])
    return np.stack(columns, axis=-1)


def fit_logistic(A, t, steps=9):
    beta = np.zeros(A.shape[1])
    for _ in range(steps):
        p = sigmoid(A @ beta)
        H = (A.T * (p * (1 - p) + 1e-9)) @ A + 1e-6 * np.eye(len(beta))
        beta += np.clip(np.linalg.solve(H, A.T @ (t - p)), -3, 3)
    return beta


def study(rng):
    x = rng.uniform(-2, 2, N)
    t = (rng.random(N) < true_propensity(x)).astype(float)
    y = true_mean(x, t) + rng.normal(size=N)

    # the two nuisance models
    A = features(x, OUTCOME_MODEL)
    beta1, beta0 = (np.linalg.lstsq(A[t == g], y[t == g], rcond=None)[0] for g in (1, 0))
    gamma = fit_logistic(features(x, PROPENSITY_MODEL), t)
    floor = max(CLIP, 1e-4)
    e = np.clip(sigmoid(features(x, PROPENSITY_MODEL) @ gamma), floor, 1 - floor)

    mu1, mu0 = A @ beta1, A @ beta0
    w1, w0 = t / e, (1 - t) / (1 - e)                # one over the chance of the treatment received
    estimates = {
        "regression only": np.mean(mu1 - mu0),
        "IPW": np.mean(w1 * y - w0 * y),
        "IPW (Hájek)": w1 @ y / w1.sum() - w0 @ y / w0.sum(),
        "AIPW": np.mean(mu1 - mu0 + w1 * (y - mu1) - w0 * (y - mu0)),
    }
    return estimates, dict(x=x, t=t, y=y, w=w1 + w0, beta1=beta1, beta0=beta0, gamma=gamma)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
first, data = study(rng)
runs = [study(rng)[0] for _ in range(REPEATS)]
results = {name: np.array([r[name] for r in runs]) for name in first}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "hist"], ["prop", "hist"]], figsize=(10, 5.6),
                             height_ratios=[2, 1], layout="constrained")
grid = np.linspace(-2, 2, 200)
for g, color, name in [(1, "C1", "treated"), (0, "C0", "untreated")]:
    m = data["t"] == g
    ax["data"].scatter(data["x"][m], data["y"][m], s=6 * data["w"][m], color=color, alpha=0.45, lw=0,
                       label=name)
    ax["data"].plot(grid, features(grid, OUTCOME_MODEL) @ data[f"beta{g}"], color=color, lw=2.5)
ax["data"].set(title="one study: dot area = weight, lines = outcome model", ylabel="outcome y")
ax["data"].legend()
ax["prop"].plot(grid, true_propensity(grid), color="0.4", ls="--", label="true")
fitted = sigmoid(features(grid, PROPENSITY_MODEL) @ data["gamma"])
ax["prop"].plot(grid, np.clip(fitted, CLIP, 1 - CLIP), color="C6", label="fitted")
ax["prop"].set(xlabel="covariate x", ylabel="P(treated)", ylim=(0, 1))
ax["prop"].legend()

edges = np.linspace(-1.2, 2.2, 69)
for row, (name, color) in enumerate(zip(results, ["C3", "C7", "C4", "C2"])):
    counts = np.histogram(np.clip(results[name], edges[0], edges[-1]), edges)[0]
    base = len(results) - 1 - row
    ax["hist"].bar(edges[:-1], 0.85 * counts / counts.max(), np.diff(edges), bottom=base, color=color,
                   align="edge")
    ax["hist"].plot([results[name].mean()] * 2, [base, base + 0.95], "k:", lw=2)
ax["hist"].axvline(TRUE_ATE, color="k", lw=1.5)
ax["hist"].set(title=f"{REPEATS} studies (line: truth, dotted: mean)", xlabel="estimated ATE",
               yticks=[3.4, 2.4, 1.4, 0.4], yticklabels=list(results))

print(f"outcome model {OUTCOME_MODEL}, propensity model {PROPENSITY_MODEL}, true ATE = {TRUE_ATE:g}")
print(f"{'estimator':<18}{'one study':>10}{'bias':>8}{'SD':>7}")
for name, v in results.items():
    print(f"{name:<18}{first[name]:>10.2f}{v.mean() - TRUE_ATE:>8.2f}{v.std():>7.2f}")
w = data["w"]
print(f"largest weight {w.max():.1f}, effective sample size {w.sum()**2 / (w @ w):.0f} of {N}")
plt.show()
