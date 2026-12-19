"""Log loss & Brier score: grading probabilities.

Shows what you lose on average by reporting a probability p when the truth is q, and how both scores
react when a model is too timid, too confident or biased on a simulated dataset.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRUE_Q = 0.7       # true probability of the event
REPORTED_P = 0.9   # probability you report
SHARPNESS = 1.0    # dataset: logit multiplier k of the model (1 = calibrated, > 1 = over-confident)
BIAS = 0.0         # dataset: logit shift b of the model
SEED = 13
N = 4000


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# expected penalty for reporting p minus the expected penalty for the honest report q
REGRET = {
    "log loss: KL(q‖p)": lambda p, q: q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p)),
    "Brier: (p − q)²": lambda p, q: (p - q) ** 2,
    "absolute error (improper)": lambda p, q: q * (1 - p) + (1 - q) * p - min(q, 1 - q),
}


def log_loss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y):
    return np.mean((p - y) ** 2)


def skill(score, p, y):
    """1 = perfect, 0 = no better than forecasting the base rate for everyone."""
    return 1 - score(p, y) / score(np.full(len(y), y.mean()), y)


def murphy(p, y, bins=10):
    """Brier score = reliability − resolution + uncertainty (up to a small within-bin term)."""
    which = np.minimum((p * bins).astype(int), bins - 1)
    reliability = resolution = 0
    for k in np.unique(which):
        inside = which == k
        reliability += inside.mean() * (p[inside].mean() - y[inside].mean()) ** 2
        resolution += inside.mean() * (y[inside].mean() - y.mean()) ** 2
    return reliability, resolution, y.mean() * (1 - y.mean())


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
true_logit = rng.normal(-0.4, 1.6, N)
y = (rng.uniform(size=N) < sigmoid(true_logit)).astype(float)
model = sigmoid(SHARPNESS * true_logit + BIAS)

ks = np.linspace(0.2, 3, 57)
skills = np.array([[skill(score, sigmoid(k * true_logit + BIAS), y) for score in (log_loss, brier)] for k in ks])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained")
p = np.linspace(0.002, 0.998, 500)
for (name, regret), color in zip(REGRET.items(), ["C0", "C1", "C6"]):
    top.plot(p, regret(p, TRUE_Q), color=color, lw=2.3, label=name)
    top.plot(REPORTED_P, regret(REPORTED_P, TRUE_Q), "o", color=color)
top.axvline(TRUE_Q, color="0.5", ls="--", label=f"true probability q = {TRUE_Q}")
top.set(title=f"regret for reporting p (dots: p = {REPORTED_P})", xlabel="reported probability p",
        ylabel="expected regret", ylim=(-0.01, 0.8), xlim=(0, 1))
top.legend(loc="upper left" if TRUE_Q < 0.5 else "lower left")

for i, name in enumerate(["log-loss skill", "Brier skill"]):
    bottom.plot(ks, skills[:, i], color=f"C{i}", lw=2.4, label=name)
    bottom.plot(SHARPNESS, skill([log_loss, brier][i], model, y), "o", color=f"C{i}")
bottom.axhline(0, color="0.4", lw=1, label="forecasting the base rate")
bottom.axvline(1, color="0.6", ls="--", label="calibrated, k = 1")
bottom.axvline(SHARPNESS, color="k", lw=1.2, label=f"your model, k = {SHARPNESS}")
bottom.set(title=f"dataset of {N} cases, bias {BIAS}", xlabel="model sharpness k (logit multiplier)",
           ylabel="skill compared with the base rate", ylim=(max(-0.6, skills.min() - 0.05), skills.max() + 0.06))
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3)

print(f"one case, p = {REPORTED_P}           log loss    Brier")
print(f"event happens             {-np.log(REPORTED_P):>8.3f} {(1 - REPORTED_P) ** 2:>8.3f}")
print(f"event does not happen     {-np.log(1 - REPORTED_P):>8.3f} {REPORTED_P**2:>8.3f}")
kl, squared, _ = [regret(REPORTED_P, TRUE_Q) for regret in REGRET.values()]
print(f"expected regret (q = {TRUE_Q})  {kl:>8.3f} {squared:>8.3f}")
print(f"dataset                   {log_loss(model, y):>8.3f} {brier(model, y):>8.4f}")
print(f"skill                     {skill(log_loss, model, y):>8.3f} {skill(brier, model, y):>8.3f}")
reliability, resolution, uncertainty = murphy(model, y)
print(f"\nBrier parts: reliability {reliability:.4f} − resolution {resolution:.4f} + uncertainty {uncertainty:.4f}"
      f" = {reliability - resolution + uncertainty:.4f}")
plt.show()
