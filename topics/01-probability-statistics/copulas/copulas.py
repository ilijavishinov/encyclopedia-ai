"""Copulas: separate how two variables depend from how each one is distributed.

Samples uniform ranks (U, V) from a copula, sends them through any two marginals, and measures
the overall rank correlation and how often both variables are extreme together.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, ndtri, stdtr

# --- knobs (same as on the page) ---------------------------------------
COPULA = "Clayton"         # Gaussian, Student t, Clayton, Gumbel
TAU = 0.5                  # Kendall's tau, the overall strength of dependence
MARGINAL_X = "normal"      # normal, exponential, uniform, log-normal
MARGINAL_Y = "exponential"
Q = 0.05                   # size of the two corners
SAMPLES = 4000
SEED = 1
NU = 4                     # degrees of freedom of the Student t copula

MARGINALS = {              # inverse CDFs: rank -> value
    "normal": ndtri,
    "exponential": lambda u: -np.log(1 - u),
    "uniform": lambda u: u,
    "log-normal": lambda u: np.exp(ndtri(u)),
}


def sample_elliptical(rng, n, tau, t):
    """Correlated normals (for t: divided by a shared random scale), each sent through its own CDF."""
    rho = np.sin(np.pi * tau / 2)
    z = rng.normal(size=(n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    if not t:
        return ndtr(z), (0, 0)
    shared = np.sqrt(rng.chisquare(NU, n) / NU)
    tail = 2 * stdtr(NU + 1, -np.sqrt((NU + 1) * (1 - rho) / (1 + rho)))
    return stdtr(NU, z / shared[:, None]), (tail, tail)


def sample_clayton(rng, n, tau):
    """A shared gamma "frailty" W: when it is small, both ranks are small."""
    theta = 2 * tau / (1 - tau)
    W = rng.gamma(1 / theta, size=n)
    uv = (1 + rng.exponential(size=(n, 2)) / W[:, None])**(-1 / theta)
    return uv, (2**(-1 / theta), 0)


def sample_gumbel(rng, n, tau):
    """Same recipe with a positive stable frailty S (Kanter's formula): a large S lifts both ranks."""
    alpha = 1 - tau                        # = 1 / theta
    angle, E = np.pi * rng.random(n), rng.exponential(size=n)
    S = (np.sin(alpha * angle) / np.sin(angle)**(1 / alpha)
         * (np.sin((1 - alpha) * angle) / E)**((1 - alpha) / alpha))
    uv = np.exp(-(rng.exponential(size=(n, 2)) / S[:, None])**alpha)
    return uv, (0, 2 - 2**alpha)


def kendall(x, y):
    """Share of pairs ordered the same way minus the share ordered the opposite way."""
    n = len(x)
    agreement = sum((np.sign(x[i + 1:] - x[i]) * np.sign(y[i + 1:] - y[i])).sum() for i in range(n - 1))
    return agreement / (n * (n - 1) / 2)


def pearson(x, y):
    return np.corrcoef(x, y)[0, 1]


def ranks(x):
    return np.argsort(np.argsort(x))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
if COPULA == "Clayton":
    uv, (tail_low, tail_high) = sample_clayton(rng, SAMPLES, TAU)
elif COPULA == "Gumbel":
    uv, (tail_low, tail_high) = sample_gumbel(rng, SAMPLES, TAU)
else:
    uv, (tail_low, tail_high) = sample_elliptical(rng, SAMPLES, TAU, t=COPULA == "Student t")
u, v = np.clip(uv, 1e-9, 1 - 1e-9).T
x, y = MARGINALS[MARGINAL_X](u), MARGINALS[MARGINAL_Y](v)

low = (u <= Q) & (v <= Q)
high = (u >= 1 - Q) & (v >= 1 - Q)
corner_low = low.sum() / (u <= Q).sum()            # P(V <= q | U <= q)
corner_high = high.sum() / (u >= 1 - Q).sum()

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), layout="constrained")
for ax, a, b in [(axes[0], u, v), (axes[1], x, y)]:
    ax.scatter(a, b, s=3, color="C0", alpha=0.5)
    ax.scatter(a[low], b[low], s=9, color="C7", label=f"both in the lowest {Q:.0%}")
    ax.scatter(a[high], b[high], s=9, color="C2", label=f"both in the highest {Q:.0%}")
axes[0].fill_between([0, Q], Q, color="C7", alpha=0.15)
axes[0].fill_between([1 - Q, 1], 1 - Q, 1, color="C2", alpha=0.15)
axes[0].set(title=f"{COPULA} copula, τ = {TAU}: the ranks", xlabel="U", ylabel="V", xlim=(0, 1), ylim=(0, 1))
axes[1].set(title="the same points as data", xlabel=f"X ({MARGINAL_X})", ylabel=f"Y ({MARGINAL_Y})",
            xlim=np.quantile(x, [0.001, 0.999]), ylim=np.quantile(y, [0.001, 0.999]))   # crop a few outliers
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, markerscale=2)

print(f"{COPULA} copula, tau = {TAU}, {SAMPLES} points\n")
print(f"{'':<23}{'(U, V)':>8}{'(X, Y)':>9}")
for name, measure in [("Kendall tau", kendall), ("Spearman rho", lambda a, b: pearson(ranks(a), ranks(b))),
                      ("Pearson r", pearson)]:
    print(f"{name:<23}{measure(u, v):8.3f}{measure(x, y):9.3f}")
print()
print(f"P(V <= q | U <= q)       {corner_low:.3f} at q = {Q}   limit for q -> 0: {tail_low:.2f}")
print(f"P(V >= 1-q | U >= 1-q)   {corner_high:.3f} at q = {Q}   limit for q -> 0: {tail_high:.2f}")
plt.show()
