"""Dataset shift: covariate, label & concept shift.

The same old model meets three kinds of change. Each repair works for one of them only.
Everything is computed exactly on a fine grid of x, so there is no sampling noise.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KIND = "covariate"     # covariate, label, concept
AMOUNT = 0.6           # amount of shift, 0 to 1
REPAIR = "none"        # repair drawn in the top plot: none, reweight, class share, new labels
TRAIN_ROWS = 1000      # only used for the effective sample size

x = np.linspace(-6, 7, 521)
dx = x[1] - x[0]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def bell(mean):
    return np.exp(-(x - mean)**2 / 2) / np.sqrt(2 * np.pi)


def world(kind, s):
    """Returns the density of the inputs and the true risk P(y = 1 | x) after a shift of size s."""
    if kind == "covariate":                          # inputs move, the risk curve stays
        return bell(-1 + 2.5 * s), 0.1 + 0.85 * sigmoid(6 * (x - 0.8))
    if kind == "label":                              # classes keep their shape, their shares change
        share = 0.5 - 0.45 * s
        positive, negative = share * bell(1), (1 - share) * bell(-1)
        return positive + negative, positive / (positive + negative)
    return bell(0), sigmoid(2.5 * (x - 1.6 * s))     # inputs stay, the risk curve moves


def fit(density, risk):
    """The best logistic curve a + b x for a whole population (Newton's method)."""
    Z, w = np.c_[np.ones_like(x), x], np.zeros(2)
    for _ in range(40):
        p = sigmoid(Z @ w)
        H = (Z * (density * p * (1 - p))[:, None]).T @ Z + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, Z.T @ (density * (risk - p)))
        w = w + step * min(1, 2 / max(abs(step).max(), 1e-12))
    return sigmoid(Z @ w)


def accuracy(density, risk, model):
    return dx * np.sum(density * np.where(model > 0.5, risk, 1 - risk))


def study(kind, s):
    old_px, old_risk = world(kind, 0)
    px, risk = world(kind, s)
    old = fit(old_px, old_risk)

    # importance weights px / old_px turn the training inputs into the new ones, with the OLD labels
    reweighted = fit(old_px * (px / old_px), old_risk)

    # new class share from the share of alarms, corrected for the known error rates
    share = dx * np.sum(old_px * old_risk)
    alarm = old > 0.5
    tpr = dx * np.sum((old_px * old_risk)[alarm]) / share
    fpr = dx * np.sum((old_px * (1 - old_risk))[alarm]) / (1 - share)
    new_share = np.clip((dx * np.sum(px[alarm]) - fpr) / (tpr - fpr), 0.01, 0.99)
    factor = new_share / (1 - new_share) / (share / (1 - share))
    corrected = old * factor / (old * factor + 1 - old)

    models = {"none": old, "reweight": reweighted, "class share": corrected, "new labels": fit(px, risk)}
    edges = np.searchsorted(np.cumsum(old_px) * dx, np.arange(1, 10) / 10) + 1     # ten equal parts of the training data
    before, now = [np.array([part.sum() * dx for part in np.split(d, edges)]) for d in (old_px, px)]
    now = np.maximum(now, 1e-6)
    return {"old_px": old_px, "old_risk": old_risk, "px": px, "risk": risk, "models": models,
            "accuracy": {name: accuracy(px, risk, m) for name, m in models.items()},
            "start": accuracy(old_px, old_risk, old),
            "psi": np.sum((now - before) * np.log(now / before)),
            "n_eff": TRAIN_ROWS / (dx * np.sum(px**2 / old_px)),
            "share": (dx * np.sum(px * risk), new_share)}


# --- compute ------------------------------------------------------------
now = study(KIND, AMOUNT)
amounts = np.linspace(0, 1, 21)
path = [study(KIND, s) for s in amounts]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["world", "accuracy"], ["world", "psi"]], figsize=(11, 5), height_ratios=[2, 1],
                             layout="constrained")
a = ax["world"]
scale = 0.5 / max(now["old_px"].max(), now["px"].max())
a.fill_between(x, scale * now["old_px"], color="C0", alpha=0.25, label="inputs in training")
a.fill_between(x, scale * now["px"], color="C1", alpha=0.3, label="inputs now")
a.plot(x, now["old_risk"], color="C0", label="true risk (unchanged)" if KIND == "covariate" else "true risk in training")
if KIND != "covariate":
    a.plot(x, now["risk"], color="C1", label="true risk now")
a.plot(x, now["models"]["none"], "k--", label="old model")
colors = {"none": "k", "reweight": "C2", "class share": "C6", "new labels": "C3"}
if REPAIR != "none":
    a.plot(x, now["models"][REPAIR], color=colors[REPAIR], lw=3, label=f"repair: {REPAIR}")
a.set(title=f"{KIND} shift, {AMOUNT:.0%}", xlabel="x", ylabel="probability of y = 1", xlim=(-4.2, 5), ylim=(0, 1.02))
a.legend(loc="upper left", frameon=True)

for name in ["new labels", "reweight", "class share", "none"]:
    ax["accuracy"].plot(amounts, [p["accuracy"][name] for p in path], color=colors[name], ls="--" if name == "none" else "-",
                        lw=5 if name == "new labels" else 2, alpha=0.5 if name == "new labels" else 1,
                        label="old model" if name == "none" else name)
ax["accuracy"].set(title="accuracy on new cases", xlabel="amount of shift")
ax["accuracy"].legend(loc="best", ncols=2, frameon=True)
ax["psi"].plot(amounts, [p["psi"] for p in path])
ax["psi"].axhline(0.25, color="C7", ls="--", label="usual alarm level")
ax["psi"].set(title="PSI of the inputs", xlabel="amount of shift", ylim=(0, None))
ax["psi"].legend(loc="upper left")
for name in ("accuracy", "psi"):
    ax[name].axvline(AMOUNT, color="k", ls=":", lw=1)

print(f"{KIND} shift, {AMOUNT:.0%}.  accuracy in training: {now['start']:.1%}")
for name, value in now["accuracy"].items():
    print(f"  {name:<12}{value:>7.1%}")
print(f"effective rows after reweighting: {now['n_eff']:.1f} of {TRAIN_ROWS}")
print(f"share of y = 1: {now['share'][0]:.0%}, estimated from alarms: {now['share'][1]:.0%}")
print(f"PSI: {now['psi']:.2f}")
plt.show()
