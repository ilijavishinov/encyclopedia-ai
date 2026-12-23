"""Gradient estimators: score function, reparameterisation, Gumbel-softmax and straight-through.

Estimates the gradient of E[f(z)] for a Gaussian, Bernoulli or categorical z 2000 times and compares the
estimators' bias and spread with the exact gradient, then runs SGD with each of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DIST = "gauss"      # "gauss" (z ~ N(mu, 1), f = (z-2)^2), "bern" (f = (z-0.45)^2), "cat" (4 choices, f = |z - t|^2)
S = 1               # samples per estimate, 1 .. 64
TAU = 0.5           # Gumbel temperature, 0.1 .. 3
BASELINE = False    # leave-one-out baseline for the score function (needs S >= 2)
REPS = 2000         # estimates in the histogram
STEPS = 300         # SGD steps
SEED = 1
T4 = np.array([0.05, 0.15, 0.3, 0.5])   # categorical target: choice 4 is best
LR = {"gauss": 0.05, "bern": 1.0, "cat": 1.0}[DIST]
KINDS = ["score", "reparam"] if DIST == "gauss" else ["score", "gs", "st"]


def softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def exact(th):
    """Expected loss and its exact gradient, in closed form."""
    if DIST == "gauss":
        return (th - 2) ** 2 + 1, np.array([2 * (th - 2)])
    if DIST == "bern":
        p, f1, f0 = sigmoid(th), 0.55**2, 0.45**2
        return p * f1 + (1 - p) * f0, np.array([p * (1 - p) * (f1 - f0)])
    p, f = softmax(th), 1 - 2 * T4 + T4 @ T4
    return p @ f, p * (f - p @ f)


def estimates(th, rng, n):
    """n independent estimates of each kind, each from S samples; returns {kind: array (n, dim)}."""
    if DIST == "gauss":
        z = th + rng.normal(size=(n, S, 1))
        f, score, per = (z - 2) ** 2, z - th, {"reparam": 2 * (z - 2)}
    elif DIST == "bern":
        u = rng.uniform(1e-12, 1 - 1e-12, (n, S, 1))
        logistic = np.log(u) - np.log1p(-u)                 # logistic noise = difference of two Gumbels
        z, y = (th + logistic > 0).astype(float), sigmoid((th + logistic) / TAU)
        dy = y * (1 - y) / TAU
        f, score = (z - 0.45) ** 2, z - sigmoid(th)
        per = {"gs": 2 * (y - 0.45) * dy, "st": 2 * (z - 0.45) * dy}
    else:
        s = th + rng.gumbel(size=(n, S, 4))                  # Gumbel-max: argmax is an exact sample
        z = np.eye(4)[s.argmax(-1)]
        y = softmax(s / TAU)                                 # Gumbel-softmax relaxation
        back = lambda h: y * (h - (h * y).sum(-1, keepdims=True)) / TAU   # d f / d theta through the softmax
        f, score = ((z - T4) ** 2).sum(-1, keepdims=True), z - softmax(th)
        per = {"gs": back(2 * (y - T4)), "st": back(2 * (z - T4))}   # ST: hard z forward, soft y backward
    b = (f.sum(1, keepdims=True) - f) / (S - 1) if BASELINE and S > 1 else 0.0
    out = {"score": ((f - b) * score).mean(1)}
    out.update({k: v.mean(1) for k, v in per.items()})
    return out


rng = np.random.default_rng(SEED)
th0 = np.zeros(4) if DIST == "cat" else 0.0
J0, g0 = exact(th0)
j = 3 if DIST == "cat" else 0                                  # coordinate shown: mu, theta or the logit of choice 4
E = estimates(th0, rng, REPS)

# SGD with each estimator from the same start
curves = {}
for k in KINDS:
    th, J = np.array(th0, dtype=float), [J0]
    for _ in range(STEPS):
        g = estimates(th, rng, 1)[k][0]
        th = th - LR * g if DIST == "cat" else np.clip(th - LR * g[0], -20, 20)
        J.append(exact(th)[0])
    curves[k] = J

# --- draw ---------------------------------------------------------------
names = {"score": "score function" + (" + baseline" if BASELINE and S > 1 else ""), "reparam": "reparameterisation",
         "gs": "Gumbel-softmax", "st": "straight-through"}
cols = {"score": "C0", "reparam": "C6", "gs": "C1", "st": "C3"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
allv = np.concatenate([E[k][:, j] for k in KINDS])
lo, hi = np.quantile(allv, [0.01, 0.99])
for k in KINDS:
    v = E[k][:, j]
    ax.hist(v, bins=60, range=(min(lo, g0[j]), max(hi, g0[j])), histtype="step", lw=1.8, color=cols[k], label=names[k])
    ax.axvline(v.mean(), color=cols[k], ls=":", lw=1.4)
    print(f"{names[k]:28s} average {v.mean():+.4f}   SD {v.std():.4f}   loss after {STEPS} steps {curves[k][-1]:.4f}")
ax.axvline(g0[j], color="k", lw=2, label=f"exact {g0[j]:.4f}")
ax.set(xlabel="gradient estimate", ylabel="count", title=f"{REPS} estimates, S = {S}, tau = {TAU}")
ax.legend(fontsize=8)
for k in KINDS:
    bx.plot(curves[k], color=cols[k], label=names[k])
best = {"gauss": 1.0, "bern": 0.45**2, "cat": 1 - 2 * T4.max() + T4 @ T4}[DIST]
bx.axhline(best, color="0.6", ls="--", label="best possible")
bx.set(xlabel="SGD step", ylabel="expected loss E f(z)", title=DIST)
bx.legend(fontsize=8)
print(f"exact gradient {g0[j]:+.4f}")
plt.show()
