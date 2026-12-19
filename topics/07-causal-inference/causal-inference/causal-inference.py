"""Causal inference: confounding & adjustment.

Simulates people whose trait Z influences both who gets treated and how well they do,
then estimates the treatment effect naively and with three methods that adjust for Z.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRUE_EFFECT = 0.5   # effect of the treatment on the outcome (tau)
CONFOUNDING = 1.5   # how strongly Z drives both treatment and outcome
RANDOMIZE = False   # True: a coin flip decides who is treated (an experiment)
N = 600
SEED = 16
REPEATS = 300       # extra samples, to see how much each estimate varies


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sample(rng):
    z = rng.normal(size=N)
    p_treated = np.full(N, 0.5) if RANDOMIZE else sigmoid(0.9 * CONFOUNDING * z)
    t = (rng.random(N) < p_treated).astype(float)
    y = TRUE_EFFECT * t + CONFOUNDING * z + rng.normal(0, 0.8, N)
    return z, t, y


def naive(z, t, y):
    return y[t == 1].mean() - y[t == 0].mean()


def regression(z, t, y):
    """Least squares y ~ 1 + t + z; the coefficient of t is the effect at a fixed value of z."""
    X = np.c_[np.ones(N), t, z]
    return np.linalg.solve(X.T @ X, X.T @ y)[1]


def stratified(z, t, y, strata=5):
    """Compare treated and untreated people inside five groups with similar z, then average."""
    group = np.searchsorted(np.quantile(z, np.arange(1, strata) / strata), z, side="right")
    total = people = 0
    for g in range(strata):
        a, b = y[(group == g) & (t == 1)], y[(group == g) & (t == 0)]
        if len(a) and len(b):   # a group without both kinds of people says nothing
            size = len(a) + len(b)
            total, people = total + size * (a.mean() - b.mean()), people + size
    return total / people if people else np.nan


def propensity(z, t):
    """Logistic regression P(T = 1 | z), fitted with Newton's method."""
    X, b = np.c_[np.ones(N), z], np.zeros(2)
    for _ in range(30):
        p = sigmoid(X @ b)
        hessian = X.T @ ((p * (1 - p))[:, None] * X) + 1e-6 * np.eye(2)
        b += np.linalg.solve(hessian, X.T @ (t - p))
    return sigmoid(X @ b)


def ipw(z, t, y):
    """Weight everyone by 1 / P(the treatment they got), clipped so that no weight exceeds 100."""
    e = np.clip(propensity(z, t), 0.01, 0.99)
    return np.mean(t * y / e - (1 - t) * y / (1 - e))


METHODS = {"naive difference": naive, "regression adj.": regression,
           "stratified (5 strata)": stratified, "IPW": ipw}

# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
z, t, y = sample(rng)
estimates = {name: f(z, t, y) for name, f in METHODS.items()}
repeats = [sample(rng) for _ in range(REPEATS)]
spread = {name: np.array([f(*s) for s in repeats]) for name, f in METHODS.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "estimates"], ["data", "data"]], figsize=(9, 8),
                             height_ratios=[1, 1.7], width_ratios=[1, 1.3], layout="constrained")
places = {"Z": (0.5, 0.82, "C3"), "T": (0.15, 0.2, "C0"), "Y": (0.85, 0.2, "C2")}
arrows = [("Z", "T", "C7", 0 if RANDOMIZE else CONFOUNDING), ("Z", "Y", "C7", CONFOUNDING),
          ("T", "Y", "C1", TRUE_EFFECT)]
for start, end, color, strength in arrows:
    if strength:
        ax["graph"].annotate("", places[end][:2], places[start][:2],
                             arrowprops=dict(arrowstyle="-|>", color=color, lw=1 + abs(strength),
                                             shrinkA=15, shrinkB=15))
for name, (px, py, color) in places.items():
    ax["graph"].scatter(px, py, s=700, color=color, edgecolor="k", zorder=3)
    ax["graph"].text(px, py, name, ha="center", va="center", color="white", weight="bold", zorder=4)
ax["graph"].set(title="coin flip decides T" if RANDOMIZE else "arrows: what causes what",
                xlim=(0, 1), ylim=(0, 1))
ax["graph"].axis("off")

grey = dict(color="0.5")
for i, name in enumerate(METHODS):
    ax["estimates"].boxplot(spread[name], positions=[i], orientation="horizontal", widths=0.5,
                            showfliers=False, medianprops=grey, boxprops=grey, whiskerprops=grey)
    ax["estimates"].plot(estimates[name], i, "o", color="C6", label="this sample" if i == 0 else None)
ax["estimates"].axvline(TRUE_EFFECT, color="C1", lw=2, label="true effect")
ax["estimates"].set(title=f"estimates (boxes: {REPEATS} other samples)",
                    yticks=range(4), yticklabels=METHODS, ylim=(3.6, -0.6))
ax["estimates"].legend(loc="center right")

zs = np.array([-3.2, 3.2])
for group, color, label in [(0, "C0", "untreated"), (1, "C1", "treated")]:
    ax["data"].scatter(z[t == group], y[t == group], s=9, alpha=0.5, color=color, label=label)
    ax["data"].plot(zs, CONFOUNDING * zs + TRUE_EFFECT * group, color=color, lw=2,
                    label=f"true mean at each Z, {label}")
    ax["data"].axhline(y[t == group].mean(), color=color, ls="--", label=f"group mean, {label}")
ax["data"].set(title="naive = gap between the dashed lines; truth = gap between the solid lines",
               xlabel="confounder Z", ylabel="outcome Y", xlim=zs)
ax["data"].legend(loc="upper left")

print(f"{'true effect':<24}{TRUE_EFFECT:.3f}")
for name, value in estimates.items():
    print(f"{name:<24}{value:.3f}   average over {REPEATS} samples {spread[name].mean():.3f}")
plt.show()
