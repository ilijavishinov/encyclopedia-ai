"""Spurious correlations: ERM versus reweighting, group DRO and JTT on a 2-D shortcut toy.

Feature x1 carries the real but noisy signal, feature x2 is a clean shortcut that agrees with the label
except in a small minority. Logistic regression is trained four ways; test accuracy per group is exact.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
MINORITY = 0.05     # share of training examples whose shortcut disagrees with the label
SIGMA_S = 0.3       # noise of the shortcut feature
TEST = "balanced"   # test mix: "balanced", "reversed" (95% minority) or "same" (as in training)
SEED = 1
N, MU_C, SIGMA_C, MU_S = 400, 1.0, 1.0, 1.0
L2, LR, STEPS, ETA, JTT_FIRST, UP = 1e-3, 0.5, 1500, 0.05, 100, 20
GROUPS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]   # (label y, shortcut a)

rng = np.random.default_rng(SEED)
y = np.where(np.arange(N) % 2, 1, -1)
minority = np.arange(N) // 2 < round(MINORITY * N) / 2          # split evenly between the classes
a = np.where(minority, -y, y)
X = np.c_[MU_C * y + SIGMA_C * rng.standard_normal(N), MU_S * a + SIGMA_S * rng.standard_normal(N)]
g = np.array([GROUPS.index((yi, ai)) for yi, ai in zip(y, a)])
n_g = np.bincount(g, minlength=4)


def losses(th):
    z = y * (X @ th[:2] + th[2])
    return np.logaddexp(0, -z), z


def step(th, w):
    """One gradient step on the w-weighted logistic loss (w sums to 1) plus an L2 penalty."""
    _, z = losses(th)
    s = w * -y / (1 + np.exp(z))
    grad = np.r_[X.T @ s + L2 * th[:2], s.sum()]
    return th - LR * grad


def train(method):
    th = np.zeros(3)
    w = np.full(N, 1 / N) if method in ("erm", "jtt") else 1 / (4 * n_g[g])
    q, flagged = np.full(4, 0.25), None
    for t in range(STEPS + (JTT_FIRST if method == "jtt" else 0)):
        if method == "dro":           # exponentiated-gradient update of the group weights
            group_loss = np.bincount(g, losses(th)[0], minlength=4) / np.maximum(n_g, 1)
            q = q * np.exp(ETA * group_loss) * (n_g > 0)
            q /= q.sum()
            w = q[g] / n_g[g]
        th = step(th, w)
        if method == "jtt" and t + 1 == JTT_FIRST:   # retrain from scratch, ERM's mistakes counted UP times
            flagged = losses(th)[1] <= 0
            w = np.where(flagged, UP, 1.0)
            w, th = w / w.sum(), np.zeros(3)
    return th, q, flagged


def group_acc(th):
    """Exact accuracy inside each Gaussian test group: the score is normal there."""
    return np.array([norm.cdf(yy * (th[0] * MU_C * yy + th[1] * MU_S * aa + th[2])
                              / np.hypot(th[0] * SIGMA_C, th[1] * SIGMA_S)) for yy, aa in GROUPS])


m = {"balanced": 0.5, "reversed": 0.95, "same": MINORITY}[TEST]
mix = np.array([(1 - m) / 2 if yy == aa else m / 2 for yy, aa in GROUPS])
results = {k: train(k) for k in ["erm", "rw", "dro", "jtt"]}
names = {"erm": "ERM", "rw": "reweight", "dro": "group DRO", "jtt": "JTT"}

# --- draw ---------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 5.2), layout="constrained")
for cls, c in [(1, "C0"), (-1, "C1")]:
    maj, mino = (y == cls) & ~minority, (y == cls) & minority
    a1.scatter(*X[maj].T, s=6, color=c, alpha=0.5)
    a1.scatter(*X[mino].T, s=40, facecolors="none", edgecolors=c, lw=1.5)
xs = np.array([-3.6, 3.6])
for (k, (th, _, _)), c in zip(results.items(), ["C7", "C2", "C3", "C4"]):
    a1.plot(xs, -(th[0] * xs + th[2]) / th[1], color=c, lw=2, label=names[k])
a1.axvline(0, color="0.6", ls="--", lw=1, label="best rule from x1 alone")
a1.set(xlim=(-3.6, 3.6), ylim=(-2.6, 2.6), xlabel="x1 core feature (noisy)", ylabel="x2 shortcut",
       title="Boundaries (rings = minority)")
a1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

width = 0.2
for j, (k, (th, _, _)) in enumerate(results.items()):
    acc = group_acc(th)
    a2.bar(np.arange(4) + (j - 1.5) * width, acc, width, label=names[k], color=["C7", "C2", "C3", "C4"][j])
a2.axhline(norm.cdf(MU_C / SIGMA_C), color="0.6", ls="--", lw=1)
a2.set_xticks(range(4), [f"{'A' if yy > 0 else 'B'} · {'up' if aa > 0 else 'down'}\n"
                         f"{'majority' if yy == aa else 'minority'}, n={n_g[i]}" for i, (yy, aa) in enumerate(GROUPS)])
a2.set(ylim=(0, 1.05), ylabel="test accuracy (exact)", title="Accuracy per group")
a2.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))

print(f"minority share {MINORITY:.0%}, shortcut noise {SIGMA_S}, test mix: {TEST}")
for k, (th, q, flagged) in results.items():
    acc = group_acc(th)
    z = y * (X @ th[:2] + th[2]) > 0
    train_worst = min(z[g == i].mean() for i in range(4) if n_g[i])
    extra = f"   error set {flagged.sum()} ({(flagged & minority).sum()} minority)" if flagged is not None else ""
    print(f"{names[k]:>9}: train {z.mean():.1%} (worst {train_worst:.1%})   test {acc @ mix:.1%} "
          f"(worst {acc.min():.1%})   weight on shortcut {abs(th[1]) / abs(th[:2]).sum():.0%}{extra}")
plt.show()
