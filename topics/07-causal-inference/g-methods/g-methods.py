"""Time-varying treatment with treatment-confounder feedback: regression vs the g-formula and an IP-weighted MSM.

Two visits: L0 -> A0 -> L1 -> A1 -> Y, where A0 lowers L1 and a hidden U affects L1 and Y. The estimand is
E[Y^{1,1}] - E[Y^{0,0}] = 2 theta + phi. Repeats the study REPS times and compares four estimators.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

# --- knobs (same as on the page) ---------------------------------------
PHI = 1.0     # feedback: A0 lowers L1 by PHI (0..2)
THETA = 1.0   # true direct effect per visit (-1..2)
CONF = 1.0    # confounding: how strongly L raises the chance of treatment (0..2)
U = 0.8       # strength of the hidden common cause of L1 and Y (0..1.5)
SEED = 1
N, REPS = 2000, 200
NAMES = ["naive: Y ~ A0 + A1", "adjusted: + L0 + L1", "g-formula", "IP-weighted MSM"]


def simulate(rng):
    u, l0 = rng.standard_normal(N), rng.standard_normal(N)
    a0 = (rng.random(N) < expit(-0.2 + CONF * l0)).astype(float)
    l1 = 0.6 * l0 - PHI * a0 + U * u + rng.normal(0, 0.6, N)
    a1 = (rng.random(N) < expit(-0.2 + CONF * l1 + 0.5 * a0)).astype(float)
    y = 10 + THETA * (a0 + a1) - l1 - U * u + rng.standard_normal(N)
    return l0, a0, l1, a1, y


def wls(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    return np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))


def logit(X, y):                                   # logistic regression by Newton's method
    b = np.zeros(X.shape[1])
    for _ in range(12):
        p = expit(X @ b)
        b = b + np.linalg.solve(X.T @ ((p * (1 - p))[:, None] * X), X.T @ (y - p))
    return b


def estimate(l0, a0, l1, a1, y):
    one = np.ones(N)
    b_naive = wls(np.c_[one, a0, a1], y)
    b_adj = wls(np.c_[one, a0, a1, l0, l1], y)
    # g-formula: model L1 given the past, then replay everyone under "always" and "never" (linear: means suffice)
    b_l1 = wls(np.c_[one, a0, l0], l1)

    def g(a):
        l1_plan = b_l1[0] + b_l1[1] * a + b_l1[2] * l0
        return np.mean(b_adj[0] + b_adj[1] * a + b_adj[2] * a + b_adj[3] * l0 + b_adj[4] * l1_plan)

    # stabilised IP weights from the treatment models with and without the confounders
    p0 = expit(np.c_[one, l0] @ logit(np.c_[one, l0], a0))
    p1 = expit(np.c_[one, a0, l1, l0] @ logit(np.c_[one, a0, l1, l0], a1))
    m0 = a0.mean()
    m1 = np.where(a0 == 1, a1[a0 == 1].mean(), a1[a0 == 0].mean())
    num = np.where(a0 == 1, m0, 1 - m0) * np.where(a1 == 1, m1, 1 - m1)
    den = np.where(a0 == 1, p0, 1 - p0) * np.where(a1 == 1, p1, 1 - p1)
    w = num / den
    b_msm = wls(np.c_[one, a0, a1], y, w)
    return [b_naive[1] + b_naive[2], b_adj[1] + b_adj[2], g(1) - g(0), b_msm[1] + b_msm[2]], w.max()


rng = np.random.default_rng(SEED)
results = np.array([estimate(*simulate(rng))[0] for _ in range(REPS)])
first, wmax = estimate(*simulate(np.random.default_rng(SEED)))
truth = 2 * THETA + PHI

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for i, name in enumerate(NAMES):
    yy = 3 - i + rng.uniform(-0.2, 0.2, REPS)
    ax.scatter(results[:, i], yy, s=8, color=f"C{i}", alpha=0.4)
    ax.plot(results[:, i].mean(), 3 - i, "o", color=f"C{i}", ms=9, mec="k")
ax.axvline(truth, color="k", ls="--", lw=1.5, label=f"truth {truth:.2f}")
ax.set_yticks([3, 2, 1, 0], NAMES)
ax.set_xlabel("estimated effect of always vs never treating")
ax.set_title(f"{REPS} simulated studies of {N} people")
ax.legend()

print(f"truth 2θ + φ = {truth:.2f}; largest IP weight in the first sample {wmax:.1f}")
for i, name in enumerate(NAMES):
    print(f"{name:22s} first sample {first[i]:5.2f}   mean {results[:, i].mean():5.2f}   SD {results[:, i].std():.2f}")
plt.show()
