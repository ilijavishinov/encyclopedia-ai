"""Correlation: Pearson's r and Spearman's rank correlation.

Computes both from scratch for a cloud of points plus one outlier, and shows why
a single far-away point moves Pearson's r much more than the rank version.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import stdtr

# --- knobs (same as on the page) ---------------------------------------
RELATIONSHIP = "linear"  # linear, parabola, exponential, none
RHO = 0.6                # true correlation, used by "linear" only, -1 to 1
N = 60                   # number of points, 5 to 300
OUTLIER = (2.2, -2.2)    # one extra point, or None
SEED = 1


def make_data(n, rng):
    a, b = rng.normal(size=(2, n))
    if RELATIONSHIP == "linear":
        return a, RHO * a + np.sqrt(1 - RHO**2) * b
    if RELATIONSHIP == "parabola":
        return 0.9 * a, (0.9 * a) ** 2 - 0.8 + 0.25 * b
    if RELATIONSHIP == "exponential":
        return 0.9 * a, np.exp(1.2 * 0.9 * a) / 2 - 1 + 0.08 * b
    return a, b


def pearson(x, y):
    """Average product of the deviations, divided by both spreads."""
    dx, dy = x - x.mean(), y - y.mean()
    return (dx @ dy) / np.sqrt((dx @ dx) * (dy @ dy))


def ranks(v):
    """1 for the smallest value, 2 for the next one, ... (no ties here)."""
    r = np.empty(len(v))
    r[np.argsort(v)] = np.arange(1, len(v) + 1)
    return r


def spearman(x, y):
    """Pearson's r computed on the ranks."""
    return pearson(ranks(x), ranks(y))


def spearman_shortcut(x, y):
    d, n = ranks(x) - ranks(y), len(x)
    return 1 - 6 * (d @ d) / (n * (n**2 - 1))


def p_value(r, n):
    """Chance of a correlation at least this strong if the true one is 0 (two-sided t-test)."""
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r**2))
    return 2 * stdtr(n - 2, -abs(t))


# --- compute ------------------------------------------------------------
x0, y0 = make_data(N, np.random.default_rng(SEED))
x, y = (x0, y0) if OUTLIER is None else (np.r_[x0, OUTLIER[0]], np.r_[y0, OUTLIER[1]])
r, rho_s = pearson(x, y), spearman(x, y)
slope = r * y.std() / x.std()                 # least-squares line

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
panels = [(left, x, y, slope, f"values: Pearson r = {r:.2f}"),
          (right, ranks(x), ranks(y), rho_s, f"ranks: Spearman ρ = {rho_s:.2f}")]
for ax, u, v, b, title in panels:
    ax.scatter(u[:N], v[:N], s=22, color="C0", label="data")
    if OUTLIER is not None:
        ax.scatter(u[N], v[N], s=110, color="C1", edgecolor="white", label="outlier")
    ends = np.array([u.min(), u.max()])
    ax.plot(ends, v.mean() + b * (ends - u.mean()), color="C2", lw=2, label="least-squares line")
    ax.set_title(title)
left.set(xlabel="x", ylabel="y")
right.set(xlabel="rank of x", ylabel="rank of y")
fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=3)

print(f"relationship         {RELATIONSHIP}, {len(x)} points" + ("" if OUTLIER is None else " (outlier included)"))
print(f"{'':<21}all points   without outlier")
print(f"{'Pearson r':<21}{r:>10.3f}{pearson(x0, y0):>18.3f}")
print(f"{'Spearman rho':<21}{rho_s:>10.3f}{spearman(x0, y0):>18.3f}")
print(f"{'  shortcut formula':<21}{spearman_shortcut(x, y):>10.3f}{spearman_shortcut(x0, y0):>18.3f}")
print(f"{'r squared':<21}{r**2:>10.3f}{pearson(x0, y0)**2:>18.3f}")
print(f"{'p-value (rho = 0)':<21}{p_value(r, len(x)):>10.3g}{p_value(pearson(x0, y0), N):>18.3g}")
plt.show()
