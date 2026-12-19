"""Item response theory for benchmarks.

Simulates which of 40 models solve which of 100 questions, then recovers every
model's ability and every question's difficulty and discrimination from the 0/1 table.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
DISCRIMINATION_SPREAD = 0.5  # log-sd of the true discriminations a
BROKEN = 8                   # percent of items with a wrong key or an ambiguous question
MEAN_ABILITY = 0.0           # how strong the models are, -1 to 3
ITERATIONS = 120
SEED = 1

MODELS, ITEMS = 40, 100
rng = np.random.default_rng(SEED)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def make_responses():
    """0/1 table (models x items) plus the true abilities and which items are broken."""
    ability = MEAN_ABILITY + rng.normal(size=MODELS)
    difficulty = rng.normal(0, 1.2, ITEMS)
    discrimination = np.exp(rng.normal(0, DISCRIMINATION_SPREAD, ITEMS))
    broken = np.arange(ITEMS) < round(ITEMS * BROKEN / 100)
    wrong_key = np.arange(ITEMS) % 2 == 1
    discrimination[broken & wrong_key] = -1    # wrong answer key: stronger models "fail" more often
    discrimination[broken & ~wrong_key] = 0    # ambiguous question: a coin flip for everyone
    p = sigmoid(discrimination * (ability[:, None] - difficulty))
    return (rng.random(p.shape) < p).astype(int), ability, broken


def fit_2pl(y):
    """Damped Newton steps on the log posterior. Priors: theta ~ N(0, 1), b ~ N(0, 3^2), a ~ N(1, 2^2)."""
    z = logit(y.mean(axis=1))
    theta = (z - z.mean()) / z.std()           # start from the raw accuracies
    b, a = -logit(y.mean(axis=0)), np.ones(ITEMS)
    for _ in range(ITERATIONS):
        distance = theta[:, None] - b
        p = sigmoid(a * distance)
        residual, weight = y - p, p * (1 - p)  # gradient and curvature of the log-likelihood in the logit
        # each step is gradient / curvature; the terms without a sum come from the priors
        theta_step = ((a * residual).sum(axis=1) - theta) / ((a**2 * weight).sum(axis=1) + 1)
        b_step = (-(a * residual).sum(axis=0) - b / 9) / ((a**2 * weight).sum(axis=0) + 1 / 9)
        a_step = (((distance * residual).sum(axis=0) - (a - 1) / 4)
                  / ((distance**2 * weight).sum(axis=0) + 1 / 4))
        theta = theta + 0.7 * theta_step
        b = np.clip(b + 0.7 * b_step, -6, 6)
        a = np.clip(a + 0.7 * a_step, -3, 4)
    return theta, a, b


def information(t):
    """Test information at ability t: items near their difficulty contribute most."""
    p = sigmoid(a * (np.asarray(t)[..., None] - b))
    return (a**2 * p * (1 - p)).sum(axis=-1)


def rank_correlation(x, y):
    return np.corrcoef(x.argsort().argsort(), y.argsort().argsort())[0, 1]


# --- simulate and fit ---------------------------------------------------
y, true_ability, broken = make_responses()
theta, a, b = fit_2pl(y)
flagged = a < 0.3

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
rows, cols = np.argsort(-theta), np.argsort(b)
top.imshow(y[rows][:, cols], aspect="auto", cmap=ListedColormap(["0.9", "C0"]), interpolation="nearest",
           extent=(0, ITEMS, MODELS, 0))
position = np.arange(ITEMS) + 0.5
for mask, height, color, label in [(flagged, MODELS + 1.5, "C7", "flagged by the fit: a < 0.3"),
                                   (broken, MODELS + 3.8, "k", "truly broken item")]:
    top.plot(position[mask[cols]], np.full(mask.sum(), height), "s", color=color, ms=4.5, label=label)
top.plot([], [], "s", color="C0", label="solved")
top.plot([], [], "s", color="0.9", label="failed")
top.grid(False)
top.set(title="who solved what, sorted by the fit", xlabel="items: easy → hard (fitted b)",
        ylabel="models: weak → strong", xticks=[], yticks=[], ylim=(MODELS + 5.3, 0))
top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncols=4)

t = np.linspace(-4, 4, 161)
for i in range(ITEMS):
    ax.plot(t, sigmoid(a[i] * (t - b[i])), color="C7" if flagged[i] else "C0", lw=1.6 if flagged[i] else 0.8,
            alpha=0.9 if flagged[i] else 0.25)
ax.plot(t, information(t) / information(t).max(), color="C1", ls="--", lw=2)
ax.plot(theta, np.zeros(MODELS), "|", color="k", ms=14)
for color, style, label in [("C0", "-", "items: chance to solve"), ("C7", "-", "flagged items"),
                            ("C1", "--", "test information (max = 1)"), ("k", "-", "ticks: fitted models")]:
    ax.plot([], [], color=color, ls=style, label=label)
ax.set(title="item characteristic curves", xlabel="ability θ (fitted scale)", ylabel="P(correct)",
       xlim=(-4, 4))
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

best = theta.argmax()
peak = t[information(t).argmax()].round(1) + 0.0      # (+ 0.0 turns -0.0 into 0.0)
print(f"rank correlation with the true ability   IRT {rank_correlation(theta, true_ability):.3f}, "
      f"raw accuracy {rank_correlation(y.mean(axis=1), true_ability):.3f}")
print(f"items flagged                            {flagged.sum()} "
      f"({(flagged & broken).sum()} of {broken.sum()} broken items caught)")
print(f"SE of the best model's ability           {1 / np.sqrt(information(theta[best])):.2f}")
print(f"test information peaks at                θ = {peak:.1f} "
      f"({(theta > peak).sum()} of {MODELS} models are above it)")
print(f"mean accuracy                            {y.mean():.1%}")
plt.show()
