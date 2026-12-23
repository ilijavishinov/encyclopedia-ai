"""Selection bias on a collider: two independent traits become correlated among the selected.

Talent X and looks Y are standard normal with true slope BETA. People are ranked by a score
(the chosen combination of the traits plus normal noise) and the top SHARE are selected.
Compares the slope of Y on X in everyone, among the selected, among the selected adjusting for
the score, and among the selected weighted by 1 / P(selected); also the exact large-sample
correlation among the selected (Pearson-Lawley selection formula).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
RULE = "sum"     # who gets selected: "sum" (talent + looks), "or" (either high), "x" (talent), "y" (looks)
SHARE = 0.2      # share selected
NOISE = 0.3      # SD of the noise in the selection score
BETA = 0.0       # true slope of looks on talent
SEED = 1
N = 2000
COEF = {"sum": (1, 1), "x": (1, 0), "y": (0, 1)}

rng = np.random.default_rng(SEED)
x = rng.standard_normal(N)
y = BETA * x + np.sqrt(1 - BETA**2) * rng.standard_normal(N)
raw = np.maximum(x, y) if RULE == "or" else COEF[RULE][0] * x + COEF[RULE][1] * y
z = raw + NOISE * rng.standard_normal(N)
c = np.sort(z)[::-1][max(5, round(SHARE * N)) - 1]           # this sample's cut-off
sel = z >= c
pi = norm.sf(c, loc=raw, scale=NOISE)                       # chance of selection given the traits


def slope(xs, ys, w=None):
    w = np.ones_like(xs) if w is None else w
    mx, my = np.average(xs, weights=w), np.average(ys, weights=w)
    return np.sum(w * (xs - mx) * (ys - my)) / np.sum(w * (xs - mx) ** 2)


def slope_adjusted(xs, zs, ys):          # coefficient of x in a regression of y on x and z
    A = np.c_[np.ones_like(xs), xs, zs]
    return np.linalg.lstsq(A, ys, rcond=None)[0][1]


def exact(rule, share, s, beta):         # large-sample corr and slope among the selected, linear scores only
    if rule not in COEF:
        return None
    a, b = COEF[rule]
    cxz, cyz, vz = a + b * beta, a * beta + b, a * a + b * b + 2 * a * b * beta + s * s
    al = norm.isf(share)
    lam = norm.pdf(al) / norm.sf(al)
    k = lam * (lam - al) if share < 0.999 else 0.0             # 1 - Var(Z | Z > c) / Var Z
    cxy, vx, vy = beta - cxz * cyz / vz * k, 1 - cxz**2 / vz * k, 1 - cyz**2 / vz * k
    return cxy / np.sqrt(vx * vy), cxy / vx


xs, ys, w = x[sel], y[sel], 1 / np.maximum(pi[sel], 1e-12)
th = exact(RULE, SHARE, NOISE, BETA)
print(f"selected {sel.sum()} of {N}")
print(f"corr: everyone {np.corrcoef(x, y)[0, 1]:.2f}, selected {np.corrcoef(xs, ys)[0, 1]:.2f}"
      + (f" (exact {th[0]:.2f})" if th else ""))
print(f"slope: true {BETA:.2f}, everyone {slope(x, y):.2f}, selected {slope(xs, ys):.2f}, "
      f"adjusting for the score {slope_adjusted(xs, z[sel], ys):.2f}, weighted {slope(xs, ys, w):.2f} "
      f"(largest weight {w.max():.0f})")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
a1.scatter(x[~sel], y[~sel], s=4, c="0.6", alpha=0.4, label="not selected")
a1.scatter(xs, ys, s=6, c="C0", label="selected")
g = np.linspace(-3.5, 3.5, 2)
a1.plot(g, y.mean() + slope(x, y) * (g - x.mean()), "k--", lw=2, label="fit in everyone")
a1.plot(g, ys.mean() + slope(xs, ys) * (g - xs.mean()), c="C3", lw=2.5, label="fit among selected")
a1.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), xlabel="talent X", ylabel="looks Y", title="Who got in")
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9)

shares = np.linspace(0.02, 1, 30)
zs = np.sort(z)[::-1]
meas = [np.corrcoef(x[z >= zs[max(4, round(f * N)) - 1]], y[z >= zs[max(4, round(f * N)) - 1]])[0, 1] for f in shares]
a2.axhline(BETA, c="k", ls="--", lw=1.2, label="true correlation β")
if RULE in COEF:
    ff = np.linspace(0.02, 1, 200)
    a2.plot(ff, [exact(RULE, f, NOISE, BETA)[0] for f in ff], c="C4", lw=2, label="exact (Pearson–Lawley)")
a2.plot(shares, meas, "o", c="C3", ms=4, label="measured in this sample")
a2.set(xlim=(0, 1), ylim=(-1, 1), xlabel="share selected", ylabel="corr(X, Y) among the selected",
       title="The tighter the filter, the stronger the bias")
a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9)
plt.show()
