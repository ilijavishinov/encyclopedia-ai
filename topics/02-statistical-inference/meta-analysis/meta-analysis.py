"""Meta-analysis: fixed effect, DerSimonian–Laird random effects, Egger's test and trim-and-fill.

Simulates a literature of two-arm studies (with an optional "publish only if significant" filter), pools it,
and draws the forest plot and the funnel plot. Finally checks the interval coverage over many literatures.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
MU = 0.3          # true mean effect (standardised mean difference)
TAU = 0.1         # heterogeneity: sd of the true effects between studies
K = 15            # published studies
SIZE = "mixed"    # people per arm: "small" (10-50), "mixed" (10-500), "large" (100-500)
Q_PUB = 1.0       # chance that a non-significant study is published (0 to 1)
SEED = 1
SIZES = {"small": (10, 50), "mixed": (10, 500), "large": (100, 500)}


def simulate(mu, tau, k, size, q_pub, rng):
    """Run studies until k are published. Returns arrays y, s, n and the published mask."""
    lo, hi = SIZES[size]
    rows = []
    while sum(r[3] for r in rows) < k and len(rows) < 20000:
        n = round(np.exp(np.log(lo) + rng.random() * np.log(hi / lo)))
        s = np.sqrt(2 / n)                        # standard error of a standardised mean difference
        y = mu + tau * rng.standard_normal() + s * rng.standard_normal()
        published = y / s > 1.96 or rng.random() < q_pub
        rows.append((y, s, n, published))
    y, s, n, pub = map(np.array, zip(*rows))
    return y, s, n, pub.astype(bool)


def pool(y, s, tau2=0.0):
    """Inverse-variance weighted mean; tau2 = 0 gives the fixed effect."""
    w = 1 / (s**2 + tau2)
    m, se = np.sum(w * y) / w.sum(), 1 / np.sqrt(w.sum())
    return m, se, m - 1.96 * se, m + 1.96 * se


def dersimonian_laird(y, s):
    w = 1 / s**2
    m = pool(y, s)[0]
    Q, df = np.sum(w * (y - m) ** 2), len(y) - 1
    tau2 = max(0.0, (Q - df) / (w.sum() - np.sum(w**2) / w.sum()))
    return Q, stats.chi2.sf(Q, df), max(0.0, (Q - df) / Q) if Q > 0 else 0.0, tau2


def egger(y, s):
    """Regress the z-score y/s on the precision 1/s: (intercept, its p-value, slope)."""
    x, z, k = 1 / s, y / s, len(y)
    b1, b0 = np.polyfit(x, z, 1)
    resid = z - b0 - b1 * x
    se0 = np.sqrt(resid @ resid / (k - 2) * (1 / k + x.mean() ** 2 / np.sum((x - x.mean()) ** 2)))
    return b0, 2 * stats.t.sf(abs(b0 / se0), k - 2), b1


def trim_and_fill(y, s):
    """L0 estimator with a fixed-effect centre; studies are assumed missing on the left."""
    k, order, k0 = len(y), np.argsort(-y), 0
    for _ in range(30):
        keep = order[k0:]
        m = pool(y[keep], s[keep])[0]
        dev = y - m
        ranks = np.argsort(np.argsort(np.abs(dev))) + 1
        L0 = (4 * ranks[dev > 0].sum() - k * (k + 1)) / (2 * k - 1)
        new = int(min(k - 2, max(0, round(L0))))
        if new == k0:
            break
        k0 = new
    yf, sf = 2 * m - y[order[:k0]], s[order[:k0]]
    y2, s2 = np.r_[y, yf], np.r_[s, sf]
    return k0, yf, sf, pool(y2, s2, dersimonian_laird(y2, s2)[3])[0]


# --- one literature -----------------------------------------------------
rng = np.random.default_rng(SEED)
y_all, s_all, n_all, pub = simulate(MU, TAU, K, SIZE, Q_PUB, rng)
y, s, n = y_all[pub], s_all[pub], n_all[pub]
fe = pool(y, s)
Q, pQ, I2, tau2 = dersimonian_laird(y, s)
re = pool(y, s, tau2)
half = stats.t.ppf(0.975, K - 2) * np.sqrt(tau2 + re[1] ** 2)
b0, p_egger, b1 = egger(y, s)
k0, yf, sf, tf_est = trim_and_fill(y, s)

# --- draw ---------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5.6), layout="constrained")
o = np.argsort(s)
rows = np.arange(K)[::-1] + 3
w = 1 / (s[o] ** 2 + tau2)
a1.errorbar(y[o], rows, xerr=1.96 * s[o], fmt="none", ecolor="C0", lw=1)
a1.scatter(y[o], rows, s=20 + 120 * w / w.max(), marker="s", color="C0", label="study ± 1.96 SE (size ∝ weight)")
a1.errorbar([fe[0]], [1.6], xerr=[[fe[0] - fe[2]], [fe[3] - fe[0]]], fmt="D", color="C1", label="fixed effect")
a1.errorbar([re[0]], [0.6], xerr=[[re[0] - re[2]], [re[3] - re[0]]], fmt="D", color="C6", label="random effects")
a1.hlines(0.1, re[0] - half, re[0] + half, color="C6", lw=2, label="prediction interval")
a1.axvline(0, color="0.6", lw=1)
a1.axvline(MU, color="C2", ls="--", lw=1.2, label="true mean μ")
a1.set(yticks=[], xlabel="effect (standardised mean difference)", title="Forest plot")
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5, markerscale=0.6)

smax = s_all.max() * 1.05
a2.scatter(y_all[~pub], s_all[~pub], facecolors="none", edgecolors="0.6", s=18, label="unpublished (hidden)")
a2.scatter(y, s, color="C0", s=22, label="published")
a2.scatter(yf, sf, facecolors="none", edgecolors="C7", s=40, lw=1.5, label=f"trim-and-fill (+{k0})")
a2.plot([fe[0] - 1.96 * smax, fe[0], fe[0] + 1.96 * smax], [smax, 0, smax], "k--", lw=0.8, label="funnel")
a2.plot([0, 1.96 * smax], [0, smax], color="C7", lw=1, label="significance line")
a2.plot([b1, b1 + b0 * smax], [0, smax], color="C3", lw=2, label="Egger's line")
a2.set(xlim=(-1.5, 2.2), ylim=(smax, 0), xlabel="effect", ylabel="standard error", title="Funnel plot")
a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7.5)

print(f"published {K} of {len(y_all)} studies run")
print(f"fixed effect    {fe[0]:.3f} [{fe[2]:.3f}, {fe[3]:.3f}]")
print(f"random effects  {re[0]:.3f} [{re[2]:.3f}, {re[3]:.3f}]   prediction [{re[0] - half:.2f}, {re[0] + half:.2f}]")
print(f"Q = {Q:.2f} (p = {pQ:.4f})   I² = {I2:.0%}   tau = {np.sqrt(tau2):.3f} (true {TAU})")
print(f"Egger intercept {b0:.2f} (p = {p_egger:.4f})   trim-and-fill: +{k0} studies -> {tf_est:.3f}")

# coverage of the two 95% intervals over many literatures with these knobs
hit = np.zeros(2)
for r in range(300):
    yy, ss, _, pp = simulate(MU, TAU, K, SIZE, Q_PUB, np.random.default_rng(1000 + r))
    yy, ss = yy[pp], ss[pp]
    for j, t2 in enumerate([0.0, dersimonian_laird(yy, ss)[3]]):
        _, _, lo, hi = pool(yy, ss, t2)
        hit[j] += lo <= MU <= hi
print(f"over 300 literatures the 95% interval contained μ: fixed {hit[0] / 300:.0%}, random {hit[1] / 300:.0%}")
plt.show()
