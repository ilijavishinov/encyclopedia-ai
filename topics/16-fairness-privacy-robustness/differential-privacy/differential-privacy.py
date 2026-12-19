"""Differential privacy: hide one person, keep the statistics.

Publishes a noisy count and measures how well an attacker can tell whether you are in the data,
then trains a small classifier with clipped, noisy gradients (DP-SGD with all people in every step).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
EPSILON = 1.0            # privacy budget
MECHANISM = "laplace"    # laplace, gaussian
ANSWERS = 1              # how often the same question is answered
SHARE_BUDGET = False     # True: all answers together may spend EPSILON
PEOPLE = 100             # people in the training data
SEED = 1
DELTA = 1e-5             # only for Gaussian noise
WITHOUT_YOU = 137        # the true count; with you it is one more
STEPS, LEARNING_RATE, CLIP = 30, 2.0, 1.0

rng = np.random.default_rng(SEED)


def delta_of(eps, mu):
    """Exact delta of Gaussian noise when mu = sensitivity / standard deviation (Balle & Wang, 2018)."""
    return norm.cdf(mu / 2 - eps / mu) - np.exp(eps) * norm.cdf(-mu / 2 - eps / mu)


def bisect(increasing, target, lo, hi):
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if increasing(mid) > target else (mid, hi)
    return lo


def mu_for(eps):
    return bisect(lambda mu: delta_of(eps, mu), DELTA, 1e-4, 20)


# --- part 1: a noisy count ----------------------------------------------
if MECHANISM == "laplace":
    eps_each = EPSILON / ANSWERS if SHARE_BUDGET else EPSILON
    noise = rng.laplace(0, 1 / eps_each, (200_000, ANSWERS)).mean(axis=1)   # error of the average answer
    spent = eps_each * ANSWERS                                               # budgets simply add up
else:
    mu_each = mu_for(EPSILON) / (np.sqrt(ANSWERS) if SHARE_BUDGET else 1)
    noise = rng.normal(0, 1 / mu_each, (200_000, ANSWERS)).mean(axis=1)
    mu_all = mu_each * np.sqrt(ANSWERS)          # Gaussian noise: mu only grows with the square root
    spent = bisect(lambda e: -delta_of(e, mu_all), -DELTA, 0, 200)
attacker = np.mean(noise < 0.5)      # "you are in" whenever the result is nearer to 138 than to 137
allowed = (np.exp(spent) + (DELTA if MECHANISM == "gaussian" else 0)) / (1 + np.exp(spent))

# --- part 2: private training -------------------------------------------
MEANS, SPREAD = np.array([[-0.55, -0.35], [0.55, 0.35]]), 0.5
y = np.arange(PEOPLE) % 2
X = np.c_[np.ones(PEOPLE), MEANS[y] + SPREAD * rng.normal(size=(PEOPLE, 2))]


def train(noise_multiplier):
    """Logistic regression. Nobody's gradient is longer than CLIP, and the sum gets noise in every step."""
    w = np.zeros(3)
    for _ in range(STEPS):
        gradients = (1 / (1 + np.exp(-X @ w)) - y)[:, None] * X              # one row per person
        length = np.linalg.norm(gradients, axis=1, keepdims=True)
        total = (gradients * np.minimum(1, CLIP / np.maximum(length, 1e-12))).sum(axis=0)
        total += noise_multiplier * CLIP * rng.normal(size=3)
        w -= LEARNING_RATE * total / PEOPLE
    return w


def accuracy(w):
    """Exact for two round Gaussian classes."""
    z = (w[0] + MEANS @ w[1:]) / (SPREAD * np.linalg.norm(w[1:]))
    return (norm.cdf(z[1]) + norm.cdf(-z[0])) / 2


def noise_multiplier(eps):
    return np.sqrt(STEPS) / mu_for(eps)          # STEPS releases of the gradient sum compose to mu(eps)


free = train(0)
private = [train(noise_multiplier(EPSILON)) for _ in range(12)]
grid = np.logspace(-1, 1, 11)
curve = np.array([[accuracy(train(noise_multiplier(e))) for _ in range(80)] for e in grid])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["count", "count"], ["lines", "curve"]], figsize=(9, 6.6), layout="constrained")
half = 3.4 * noise.std() + 1
bins = np.linspace(137.5 - half, 137.5 + half, 121)
for you, name in enumerate(["without you (137)", "with you (138)"]):
    truth, color = WITHOUT_YOU + you, f"C{you}"
    ax["count"].hist(truth + noise, bins, density=True, alpha=0.3, color=color, label=name)
    ax["count"].hist(truth + noise, bins, density=True, histtype="step", color=color, lw=1.5)
ax["count"].axvline(137.5, color="0.4", ls="--", lw=1, label="attacker's border")
ax["count"].set(title=f"what can be published at ε = {EPSILON:g} (answers: {ANSWERS})", yticks=[],
                xlabel="published count" if ANSWERS == 1 else f"average of {ANSWERS} published counts")
ax["count"].legend()

ax["lines"].scatter(X[:, 1], X[:, 2], s=14, c=np.where(y == 1, "C2", "C3"))
x1 = np.array([-2, 2])
for w in private:
    ax["lines"].plot(x1, -(w[0] + w[1] * x1) / w[2], color="C6", lw=1, alpha=0.7)
ax["lines"].plot(x1, -(free[0] + free[1] * x1) / free[2], "k", lw=2.5)
ax["lines"].set(title="12 private runs (purple), no privacy (black)", xlim=(-2, 2), ylim=(-1.9, 1.9))

ax["curve"].fill_between(grid, *np.quantile(curve, [0.1, 0.9], axis=1), color="C6", alpha=0.2,
                         label="middle 80% of runs")
ax["curve"].plot(grid, curve.mean(axis=1), color="C6", label="private, average")
ax["curve"].axhline(accuracy(free), color="k", label="no privacy")
ax["curve"].axvline(EPSILON, color="0.4", ls="--", lw=1)
ax["curve"].set(title=f"accuracy with {PEOPLE} people", xscale="log", xlabel="privacy budget ε")
ax["curve"].legend(loc="lower right")

print(f"budget spent on the count   {spent:.2f}")
print(f"typical error of the count  {noise.std():.2f}")
print(f"attacker guesses right      {attacker:.1%}   (guarantee: at most {allowed:.1%})")
print(f"training noise multiplier   {noise_multiplier(EPSILON):.1f}")
print(f"accuracy without privacy    {accuracy(free):.1%}")
for e, a in zip(grid[[0, 5, 10]], curve[[0, 5, 10]]):
    print(f"accuracy at ε = {e:<4.3g}        {a.mean():.1%}")
plt.show()
