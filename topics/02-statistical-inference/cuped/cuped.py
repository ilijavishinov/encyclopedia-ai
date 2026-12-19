"""CUPED: shrinking experiment noise with pre-experiment data.

Adjusts every user's metric with their own past behaviour, and repeats the whole
A/B test many times to show how much the estimate of the effect improves.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
THETA = "best"       # adjustment strength: "best" (regression slope) or a number such as 0.0 or 1.4
CORRELATION = 0.7    # between the metric before and during the test
EFFECT = 0.5         # true effect of B in minutes per day
N = 500              # users per arm
NEW_USERS = 0.0      # share of users without history (0 to 0.9)
COVARIATE = "before" # "before" the test (correct) or "during" the test (wrong: B changes it too)
SEED = 2
REPEATS = 3000

SD, MEAN = 4.0, 10.0
rng = np.random.default_rng(SEED)


def experiment(count):
    """`count` A/B tests. Returns covariate x and metric y with shape (count, 2 arms, N users)."""
    habit, luck = rng.normal(size=(2, count, 2, N))
    in_b = np.array([0, 1])[:, None]
    y = MEAN + SD * (CORRELATION * habit + np.sqrt(1 - CORRELATION**2) * luck) + EFFECT * in_b
    x = MEAN + SD * habit + (EFFECT * in_b if COVARIATE == "during" else 0)
    x = np.where(rng.random(x.shape) < NEW_USERS, MEAN, x)   # no history: use the average
    return x, y


def slope(x, y):
    """Least-squares slope of y on x, measured within the arms so the effect does not leak in."""
    dx, dy = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    return (dx * dy).sum() / (dx**2).sum()


def effect(metric):
    return metric[:, 1].mean(-1) - metric[:, 0].mean(-1)


# --- one experiment -----------------------------------------------------
x, y = experiment(1)
theta = slope(x, y) if THETA == "best" else THETA
adjusted = y - theta * (x - x.mean())

# --- many experiments (in small batches, to save memory) ----------------
plain, cuped = [], []
for _ in range(REPEATS // 100):
    xs, ys = experiment(100)
    plain.append(effect(ys))
    cuped.append(effect(ys - theta * (xs - MEAN)))
plain, cuped = np.concatenate(plain), np.concatenate(cuped)


def variance_ratio(t):
    """Theory: variance after adjusting with strength t, relative to no adjustment."""
    known = 1 - NEW_USERS
    return 1 - 2 * t * known * CORRELATION + t**2 * known


def power(mean, se):
    return norm.cdf(mean / se - 1.96) + norm.cdf(-mean / se - 1.96)


se_plain = SD * np.sqrt(2 / N)
se_cuped = se_plain * np.sqrt(variance_ratio(theta))
expected = EFFECT - theta * (EFFECT * (1 - NEW_USERS) if COVARIATE == "during" else 0)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["raw", "adj"], ["var", "hist"]], figsize=(9, 7.5), layout="constrained")
for key, metric, title in [("raw", y, "metric as measured"),
                           ("adj", adjusted, f"adjusted with θ = {theta:.2f}")]:
    for arm, color in [(0, "C1"), (1, "C0")]:
        ax[key].scatter(x[0, arm, :250], metric[0, arm, :250], s=9, alpha=0.6, color=color, label="AB"[arm])
    b = slope(x, metric)
    edge = np.array([x.min(), x.max()])
    ax[key].plot(edge, metric.mean() + b * (edge - x.mean()), "k", lw=2)
    ax[key].set(title=f"{title}: SD {metric[0, 0].std():.2f}", xlabel=f"covariate, {COVARIATE} the test",
                ylabel="minutes per day", ylim=(y.min() - 1, y.max() + 1))
ax["raw"].legend(loc="upper left")

t = np.linspace(0, 2, 200)
ax["var"].plot(t, variance_ratio(t), "C2", lw=2.2)
ax["var"].plot(theta, variance_ratio(theta), "o", color="C0", ms=9)
ax["var"].axhline(1, color="0.5", ls="--", lw=1)
ax["var"].set(title="variance of the estimate", xlabel="adjustment strength θ",
              ylabel="relative to no adjustment", ylim=(0, None))

bins = np.linspace(min(plain.min(), cuped.min()), max(plain.max(), cuped.max()), 45)
ax["hist"].hist(plain, bins, color="0.5", alpha=0.5, label="plain")
ax["hist"].hist(cuped, bins, color="C0", alpha=0.6, label="adjusted")
ax["hist"].axvline(EFFECT, color="C2", ls="--", lw=2, label="truth")
ax["hist"].set(title=f"{len(plain)} repeated experiments", xlabel="estimated effect", yticks=[])
ax["hist"].legend()

print(f"theta                      {theta:.2f}")
print(f"standard error, plain      {se_plain:.3f}   (simulated {plain.std():.3f})")
print(f"standard error, adjusted   {se_cuped:.3f}   (simulated {cuped.std():.3f})")
ratio = variance_ratio(theta)
print(f"variance removed           {1 - ratio:.0%}, worth {1 / ratio:.2f}x the users")
print(f"power                      {power(EFFECT, se_plain):.0%} -> {power(expected, se_cuped):.0%}")
print(f"average estimate           {cuped.mean():.2f}   (truth {EFFECT:.2f})")
plt.show()
