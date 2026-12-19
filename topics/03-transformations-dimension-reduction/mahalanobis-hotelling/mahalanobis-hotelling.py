"""Mahalanobis distance & Hotelling's T-squared.

Compares two groups measured on correlated variables: single t-tests against
the joint test, with exact power for a shift in every direction.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
CORRELATION = 0.8   # between the two informative variables
SHIFT = 0.5         # ordinary distance between the true group centres
DIRECTION = 315     # direction of the shift in degrees
N = 40              # people per group
VARIABLES = 2       # variables in the test; everything beyond 2 is pure noise
STUDIES = 1000      # simulated studies to check the power formula (0 = skip)
SEED = 2

rng = np.random.default_rng(SEED)
P = VARIABLES
Sigma = np.eye(P)
Sigma[0, 1] = Sigma[1, 0] = CORRELATION


def shift_vector(degrees):
    angle = np.radians(degrees)
    return np.r_[SHIFT * np.cos(angle), SHIFT * np.sin(angle), np.zeros(P - 2)]


def mahalanobis(d, S):
    return np.sqrt(d @ np.linalg.solve(S, d))


def sample_groups():
    chol = np.linalg.cholesky(Sigma)
    a, b = rng.normal(size=(2, N, P)) @ chol.T
    return a, b + shift_vector(DIRECTION)


def hotelling(a, b):
    """T-squared, its p-value, and the p-values of separate t-tests on variables 1 and 2."""
    nu = len(a) + len(b) - 2
    S = ((a - a.mean(0)).T @ (a - a.mean(0)) + (b - b.mean(0)).T @ (b - b.mean(0))) / nu   # pooled covariance
    d = b.mean(0) - a.mean(0)
    scale = len(a) * len(b) / (len(a) + len(b))
    T2 = scale * mahalanobis(d, S) ** 2
    F = (nu - P + 1) / (nu * P) * T2                      # S is estimated: rescale to an exact F statistic
    t = d[:2] * np.sqrt(scale / np.diag(S)[:2])
    return T2, stats.f.sf(F, P, nu - P + 1), 2 * stats.t.sf(abs(t), nu)


def power(noncentrality, df1, df2, level):
    """Chance that a noncentral F statistic exceeds the critical value."""
    return stats.ncf.sf(stats.f.isf(level, df1, df2), df1, df2, max(noncentrality, 1e-12))


def power_T2(degrees):
    return power(N / 2 * mahalanobis(shift_vector(degrees), Sigma) ** 2, P, 2 * N - 1 - P, 0.05)


def power_t(degrees, j):   # each t-test gets half of the 5% error budget
    return power(N / 2 * shift_vector(degrees)[j] ** 2, 1, 2 * N - 2, 0.025)


# --- compute ------------------------------------------------------------
a, b = sample_groups()
T2, p_T2, p_t = hotelling(a, b)
lam, V = np.linalg.eigh(Sigma[:2, :2])
whiten = V / np.sqrt(lam) @ V.T                           # Sigma^(-1/2): turns the ellipse into a circle
centre = shift_vector(DIRECTION)[:2]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["raw", "white"], ["power", "power"]], figsize=(9, 8), height_ratios=[1.4, 1],
                             layout="constrained")
circle = np.array([np.cos(np.linspace(0, 2 * np.pi, 100)), np.sin(np.linspace(0, 2 * np.pi, 100))]).T
for key, M, title in [("raw", np.eye(2), "as measured"), ("white", whiten, "whitened: correlation removed")]:
    for points, mean, color, name in [(a, np.zeros(2), "C0", "group A"), (b, centre, "C1", "group B")]:
        ax[key].scatter(*(points[:, :2] @ M).T, s=10, color=color, alpha=0.6, label=name)
        for k in (1, 2):                                  # 1 and 2 standard deviations
            ax[key].plot(*((k * circle @ np.linalg.cholesky(Sigma[:2, :2]).T + mean) @ M).T, color=color, lw=1.5)
    ax[key].annotate("", centre @ M, (0, 0), arrowprops=dict(arrowstyle="->", lw=2.2))
    ax[key].set(title=title, aspect="equal", xlabel="variable 1", ylabel="variable 2")
ax["raw"].legend(loc="upper left")
degrees = np.arange(0, 361, 5)
ax["power"].plot(degrees, [power_T2(d) for d in degrees], color="C6", lw=3, label=f"Hotelling's T², {P} variables")
for j, color in [(0, "C2"), (1, "C3")]:
    ax["power"].plot(degrees, [power_t(d, j) for d in degrees], color=color, label=f"t-test on variable {j + 1}")
ax["power"].axvline(DIRECTION, color="k", ls=":")
ax["power"].set(xlabel="direction of the shift (degrees)", ylabel="chance to detect it", ylim=(0, 1.2), xlim=(0, 360),
                xticks=range(0, 361, 45))
ax["power"].legend(loc="upper center", ncols=3)

print(f"true shift         ordinary {SHIFT:.2f}, Mahalanobis {mahalanobis(shift_vector(DIRECTION), Sigma):.2f}")
print(f"this sample        T2 = {T2:.2f}, p = {p_T2:.4f};  single t-tests p = {p_t[0]:.3f} and {p_t[1]:.3f}")
print(f"chance to detect   T2 {power_T2(DIRECTION):.1%}, t-tests {power_t(DIRECTION, 0):.1%} and {power_t(DIRECTION, 1):.1%}")
if STUDIES:
    results = [hotelling(*sample_groups()) for _ in range(STUDIES)]
    found_T2 = np.mean([p < 0.05 for _, p, _ in results])
    found_t = np.mean([min(p) < 0.025 for _, _, p in results])
    print(f"{STUDIES} simulations   T2 {found_T2:.1%}, at least one t-test {found_t:.1%}")
plt.show()
