"""Histograms & bin width rules: where do the classic rules land?

Draws a histogram for a chosen bin width rule, and computes the exact expected error of a histogram as
a function of the bin width, split into bias and variance.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
DISTRIBUTION = "two peaks"  # normal, two peaks, claw, right-skewed, heavy tails
N = 316
RULE = "Sturges"            # Sturges, sqrt, Scott, FD, best, or a number: your own bin width
SHIFT = 0.0                 # shift of the bin grid, as a fraction of the bin width (0 to 1)
SEED = 1


class Mixture:
    """Weighted sum of normal distributions with the same interface as scipy.stats."""
    def __init__(self, *parts):
        self.w, self.m, self.s = np.array(parts, float).T

    def pdf(self, x):
        return stats.norm.pdf(np.asarray(x)[..., None], self.m, self.s) @ self.w

    def cdf(self, x):
        return stats.norm.cdf(np.asarray(x)[..., None], self.m, self.s) @ self.w

    def rvs(self, n, random_state):
        k = random_state.choice(len(self.w), n, p=self.w)
        return random_state.normal(self.m[k], self.s[k])


DISTRIBUTIONS = {           # name: (distribution, plotted range, range that holds all probability)
    "normal": (Mixture((1, 0, 1)), (-4, 4), (-7, 7)),
    "two peaks": (Mixture((0.5, -1.6, 0.4), (0.5, 1.6, 0.4)), (-4, 4), (-6, 6)),
    "claw": (Mixture((0.5, 0, 1), *[(0.1, c, 0.1) for c in (-1, -0.5, 0, 0.5, 1)]), (-3.5, 3.5), (-7, 7)),
    "right-skewed": (stats.lognorm(0.7), (-0.5, 7), (0, 45)),
    "heavy tails": (stats.t(2), (-7, 7), (-150, 150)),
}
dist, view, full = DISTRIBUTIONS[DISTRIBUTION]


def rule_widths(x):
    n, spread = len(x), np.ptp(x)
    iqr = np.subtract(*np.quantile(x, [0.75, 0.25]))
    return {"Sturges": spread / (np.ceil(np.log2(n)) + 1),
            "sqrt": spread / np.ceil(np.sqrt(n)),
            "Scott": 3.49 * x.std(ddof=1) / n**(1 / 3),
            "FD": 2 * iqr / n**(1 / 3)}


# integral of f², needed for the bias (fine midpoint sum over twice the plotted range)
t = np.linspace(2 * view[0] - 1, 2 * view[1] + 1, 60_001)
mid = (t[1:] + t[:-1]) / 2
integral_f2 = np.sum(dist.pdf(mid)**2) * (t[1] - t[0])


def expected_error(h):
    """Exact (bias², variance) of a histogram with bin width h: no simulation needed."""
    first, last = np.floor(full[0] / h - SHIFT), np.ceil(full[1] / h - SHIFT) + 1
    p = np.diff(dist.cdf((np.arange(first, last + 1) + SHIFT) * h))   # true probability of every bin
    return integral_f2 - np.sum(p**2) / h, np.sum(p * (1 - p)) / (N * h)


# --- compute ------------------------------------------------------------
x = dist.rvs(N, random_state=np.random.default_rng(SEED))
widths = 10 ** np.linspace(-1.7, 0.9, 131)
bias2, variance = np.array([expected_error(h) for h in widths]).T
total = bias2 + variance
rules = rule_widths(x) | {"best": widths[total.argmin()]}
h = rules[RULE] if RULE in rules else float(RULE)

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained")
edges = (np.arange(np.floor(x.min() / h - SHIFT), np.ceil(x.max() / h - SHIFT) + 1) + SHIFT) * h
a.hist(x, edges, density=True, alpha=0.5, edgecolor="white", label=f"histogram, n = {N}")
grid = np.linspace(*view, 500)
a.plot(grid, dist.pdf(grid), "C1", lw=2, label="true density")
a.set(title=f"{DISTRIBUTION}, bin width {h:.3g} ({RULE})", xlim=view, xlabel="x", ylabel="density")
a.legend()

b.loglog(widths, total, "C0", lw=2.5, label="total error")
b.loglog(widths, bias2.clip(1e-9), "C2--", label="bias² (bins too wide)")
b.loglog(widths, variance, "C3--", label="variance (bins too narrow)")
b.axvline(h, color="k", ls=":", lw=1)
# labels: leftmost rule highest, so that neighbours do not overlap
inside = sorted((w, name) for name, w in rules.items() if widths[0] <= w <= widths[-1])
for i, (w, name) in enumerate(inside):
    y = sum(expected_error(w))
    b.plot(w, y, "o", color="C2" if name == "best" else "C6", mec="white", ms=7)
    b.annotate(name, (w, y), (4, 14 + 12 * (len(inside) - 1 - i)), textcoords="offset points",
               fontsize=8.5, arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.8})
b.set(xlabel="bin width h", ylabel="expected error (MISE)", ylim=(total.min() / 8, total.max() * 2.5))
b.legend(loc="lower right")

print(f"{DISTRIBUTION}, n = {N}\n{'rule':<10}{'width':>8}{'bins':>7}{'error vs best':>16}")
for name, w in rules.items():
    print(f"{name:<10}{w:>8.3f}{np.ceil(np.ptp(x) / w):>7.0f}{sum(expected_error(w)) / total.min():>15.2f}×")
plt.show()
