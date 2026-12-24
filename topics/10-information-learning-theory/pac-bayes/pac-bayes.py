"""PAC-Bayes bounds: generalisation of a randomised linear classifier.

Two Gaussian classes in 50 dimensions. The posterior is a Gaussian cloud N(m, sigma^2 I) around the trained
weights, the prior N(mu0, sigma0^2 I). We compute the exact empirical Gibbs risk, KL(Q||P) and the PAC-Bayes-kl
bound for every posterior width, and compare it with the true (test) risk.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---
N = 1000            # training examples, 50 .. 5012
DELTA = 0.05        # the bound fails with probability at most DELTA: 0.1, 0.05, 0.01, 0.001
SIGMA0 = 0.158      # prior width (the page's slider: 0.01 .. 1 on a log grid)
PRIOR = "zero"      # "zero" (data-free prior) or "half" (prior centred on a fit to the first half)
SEED = 7
D, MU, NTEST = 50, 1.2, 4000
SIGS = 10 ** np.arange(-2, 0.001, 0.05)      # the 41 allowed posterior widths
LOGK = np.log(41 * 41)                        # union bound: sigma and sigma0 may be chosen after looking

rng = np.random.default_rng(SEED)


def sample(n):
    y = rng.choice([-1, 1], n)
    X = rng.normal(size=(n, D))
    X[:, 0] += MU * y                         # classes differ only along the first axis
    return X, y


def mean_dir(X, y):
    v = (X * y[:, None]).sum(0)
    return v / np.linalg.norm(v)


def kl_bin(q, p):
    q, p = np.clip(q, 1e-12, 1 - 1e-12), np.clip(p, 1e-12, 1 - 1e-12)
    return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))


def kl_inverse(q, c):
    """Largest p with kl(q||p) <= c, by bisection."""
    lo, hi = q, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if kl_bin(q, mid) > c else (mid, hi)
    return hi


X, y = sample(N)
Xt, yt = sample(NTEST)
m = mean_dir(X, y)                            # trained weights (length 1)
if PRIOR == "half":
    h = N // 2
    mu0, Xb, yb = mean_dir(X[:h], y[:h]), X[h:], y[h:]   # the bound may only use the second half
else:
    mu0, Xb, yb = np.zeros(D), X, y
nb = len(yb)
margin = lambda X, y: y * (X @ m) / np.linalg.norm(X, axis=1)
gb, gt = margin(Xb, yb), margin(Xt, yt)

# exact Gibbs risk: a draw w ~ N(m, s^2 I) misclassifies x with probability Phi(-margin / s)
emp = np.array([norm.cdf(-gb / s).mean() for s in SIGS])
test = np.array([norm.cdf(-gt / s).mean() for s in SIGS])
r = SIGS ** 2 / SIGMA0 ** 2
kl_mean = np.sum((m - mu0) ** 2) / (2 * SIGMA0 ** 2)
kl_width = D / 2 * (r - 1 - np.log(r))
KL = kl_mean + kl_width
c = (KL + np.log(2 * np.sqrt(nb) / DELTA) + LOGK) / nb
bound_kl = np.array([kl_inverse(q, ci) for q, ci in zip(emp, c)])
bound_sqrt = np.minimum(1, emp + np.sqrt(c / 2))
k = np.argmin(bound_kl)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
a1.semilogx(SIGS, emp, color="C0", lw=2, label="empirical Gibbs risk")
a1.semilogx(SIGS, test, color="C2", lw=2, label="test Gibbs risk")
a1.semilogx(SIGS, bound_kl, color="C1", lw=2.5, label="PAC-Bayes-kl bound")
a1.semilogx(SIGS, bound_sqrt, color="C1", ls="--", label="square-root bound")
a1.axhline(0.5, color="0.6", ls=":")
a1.plot(SIGS[k], bound_kl[k], "o", color="C1")
a1.set(xlabel="posterior width sigma", ylabel="error rate", ylim=(0, 0.7), title=f"n = {nb} used by the bound")
a1.legend()
a2.semilogx(SIGS, np.full_like(SIGS, kl_mean), color="C4", lw=2, label="mean moved")
a2.semilogx(SIGS, kl_width, color="C3", lw=2, label="width mismatch")
a2.semilogx(SIGS, KL, color="k", lw=2, label="KL(Q||P)")
a2.set(xlabel="posterior width sigma", ylabel="nats", ylim=(0, max(100, 1.2 * KL[k] * 3)), title="KL(Q || P)")
a2.legend()

print(f"best sigma {SIGS[k]:.3f}: empirical Gibbs risk {emp[k]:.1%}, KL {KL[k]:.1f} nats, "
      f"kl bound {bound_kl[k]:.1%}, square-root bound {bound_sqrt[k]:.1%}, test Gibbs risk {test[k]:.1%}")
print(f"test error of the mean weights {np.mean(gt < 0):.1%} (best possible {norm.cdf(-MU):.1%})")
plt.show()
