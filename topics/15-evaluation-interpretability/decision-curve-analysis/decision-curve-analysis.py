"""Decision curve analysis.

Compares the net benefit of two risk models with "treat everyone" and "treat
no one". Both models rank the patients identically, but only A is calibrated.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PREVALENCE = 0.2   # share of patients with the disease, 0.05 .. 0.5
SEPARATION = 1.6   # how well the score separates sick from healthy
B_SHARPNESS = 2.5  # model B: logit multiplied by this (1 = calibrated, > 1 = over-confident)
B_SHIFT = 0.0      # model B: added to the logit (positive = overestimates every risk)
THRESHOLD = 0.15   # treat when the predicted risk is at least this
PATIENTS = 6000
SEED = 27


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def simulate(rng):
    """Outcomes and the logit of the exact risk given a normally distributed score."""
    sick = (rng.random(PATIENTS) < PREVALENCE).astype(int)
    score = rng.normal(SEPARATION * sick, 1)
    return sick, np.log(PREVALENCE / (1 - PREVALENCE)) + SEPARATION * score - SEPARATION**2 / 2


def net_benefit(y, risk, threshold):
    """True positives per patient, minus false positives at the exchange rate pt / (1 - pt)."""
    treated = risk >= threshold
    tp, fp = np.sum(treated & (y == 1)), np.sum(treated & (y == 0))
    return (tp - fp * threshold / (1 - threshold)) / len(y)


def treat_all(y, threshold):
    return y.mean() - (1 - y.mean()) * threshold / (1 - threshold)


def reliability(y, risk, bins=10, min_count=15):
    """Mean predicted risk and observed rate in equal-width risk bins."""
    b = np.minimum((risk * bins).astype(int), bins - 1)
    full = [k for k in range(bins) if np.sum(b == k) >= min_count]
    return [risk[b == k].mean() for k in full], [y[b == k].mean() for k in full]


def auc(y, risk):
    """Share of (sick, healthy) pairs in which the sick patient gets the higher risk."""
    ranks = np.argsort(np.argsort(risk)) + 1
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


# --- compute ------------------------------------------------------------
y, logit = simulate(np.random.default_rng(SEED))
models = {"A": sigmoid(logit), "B": sigmoid(B_SHARPNESS * logit + B_SHIFT)}
grid = np.linspace(0.01, 0.6, 60)
curves = {name: np.array([net_benefit(y, risk, t) for t in grid]) for name, risk in models.items()}
at_threshold = {name: net_benefit(y, risk, THRESHOLD) for name, risk in models.items()}
odds = THRESHOLD / (1 - THRESHOLD)
avoided = 100 * (at_threshold["A"] - treat_all(y, THRESHOLD)) / odds

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8.5), layout="constrained", height_ratios=[1.3, 1])
top.axhline(0, color="0.5", lw=1.6, label="treat none")
top.plot(grid, treat_all(y, grid), color="C3", lw=2, label="treat all")
labels = {"A": "model A (calibrated)", "B": "model B (same ranking, distorted risks)"}
for name, color, style in [("A", "C0", "-"), ("B", "C1", "--")]:
    top.plot(grid, curves[name], style, color=color, lw=2.4, label=labels[name])
    top.plot(THRESHOLD, at_threshold[name], "o", color=color, ms=7)
    bottom.plot(*reliability(y, models[name]), style, marker="o", ms=4, color=color, lw=2,
                label=f"calibration of {name}")
top.set(title="decision curves: the highest line is the best policy", xlabel="threshold probability $p_t$",
        ylabel="net benefit", xlim=(0, 0.6), ylim=(-0.06, 1.12 * y.mean()))
bottom.plot([0, 1], [0, 1], "--", color="0.7", lw=1.2, label="perfect calibration")
bottom.set(title="why B loses: its risks are distorted", xlabel="predicted risk", ylabel="observed rate",
           xlim=(0, 1), ylim=(0, 1))
for a in (top, bottom):
    a.axvline(THRESHOLD, color="k", lw=1, ls=":")
    a.legend()

print(f"threshold {THRESHOLD}: one true positive is worth {1 / odds:.2f} false positives")
print(f"net benefit, model A     {at_threshold['A']:.4f}")
print(f"net benefit, model B     {at_threshold['B']:.4f}")
print(f"net benefit, treat all   {treat_all(y, THRESHOLD):.4f}")
print(f"treatments avoided by A  {avoided:.1f} per 100 patients, compared with treating everyone")
print(f"AUC                      {auc(y, models['A']):.3f} (A), {auc(y, models['B']):.3f} (B: same order)")
plt.show()
