"""Gibbs sampling: update one coordinate at a time.

Draws from a 2-D distribution by alternating a horizontal move (new x given y) and a vertical
move (new y given x), then measures how strongly each sample still depends on earlier ones.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal, norm

# --- knobs (same as on the page) ---------------------------------------
TARGET = "gauss"   # gauss (correlated Gaussian), bimodal (mixture of two Gaussians)
RHO = 0.9          # correlation between x and y, -0.99 to 0.99
SWEEPS = 1500      # one sweep = new x, then new y (the page starts with 150; Run stops at 1500)
SEED = 3
MAX_LAG = 40

if TARGET == "gauss":
    CENTRES, SD = np.array([[0.0, 0.0]]), 1.0
else:              # two equally likely bumps at (-1.8, -1.8) and (1.8, 1.8)
    CENTRES, SD = np.array([[-1.8, -1.8], [1.8, 1.8]]), 0.6
rng = np.random.default_rng(SEED)


def draw_conditional(other, which):
    """New value of coordinate `which` (0 = x, 1 = y), given the value of the other one."""
    # which bump are we in? Its probability depends on how well it explains the fixed coordinate
    weight = norm.pdf(other, CENTRES[:, 1 - which], SD) if len(CENTRES) > 1 else np.ones(1)
    k = int(rng.random() > weight[0] / weight.sum())
    # inside one Gaussian bump, the conditional is a narrower Gaussian on the line of slope rho
    mean = CENTRES[k, which] + RHO * (other - CENTRES[k, 1 - which])
    return rng.normal(mean, SD * np.sqrt(1 - RHO**2))


def autocorrelation(x, max_lag):
    d = x - x.mean()
    return np.array([np.mean(d[:len(d) - k] * d[k:]) for k in range(max_lag + 1)]) / d.var()


def autocorrelation_time(acf):
    """tau = 1 + 2 * (sum of the autocorrelations), stopped at the first one that is close to 0."""
    small = np.flatnonzero(acf[1:] <= 0.05)
    end = small[0] if len(small) else len(acf) - 1
    return 1 + 2 * acf[1:end + 1].sum()


# --- run the chain ------------------------------------------------------
x, y = 2.5, -2.5                       # a deliberately bad starting point
path = [(x, y)]                        # every half-step, to draw the rook-like moves
for sweep in range(SWEEPS):
    x = draw_conditional(y, which=0)   # horizontal move
    path.append((x, y))
    y = draw_conditional(x, which=1)   # vertical move
    path.append((x, y))
path = np.array(path)
samples = path[2::2]                   # the state after each complete sweep

acf = autocorrelation(samples[:, 0], MAX_LAG)
tau = autocorrelation_time(acf)

# --- draw ---------------------------------------------------------------
g = np.linspace(-3.5, 3.5, 200)
grid = np.stack(np.meshgrid(g, g), -1)
cov = SD**2 * np.array([[1, RHO], [RHO, 1]])
density = np.mean([multivariate_normal(c, cov).pdf(grid) for c in CENTRES], axis=0)

fig, ax = plt.subplot_mosaic([["map", "trace"], ["map", "acf"]], figsize=(10.5, 5.6),
                             width_ratios=[1.25, 1], layout="constrained")
a = ax["map"]
a.imshow(density, origin="lower", extent=(-3.5, 3.5, -3.5, 3.5), alpha=0.5)
a.plot(*samples.T, ".", color="C1", ms=4, alpha=0.45, label="samples (after each sweep)")
a.plot(*path[-61:].T, "k", lw=1.1, label="last 30 sweeps")
a.plot(*path[-1], "o", color="C1", mec="k", ms=8, label="current point")
a.set(title=f"{TARGET}, ρ = {RHO:g} (blue = target density)", xlabel="x", ylabel="y",
      xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
a.grid(False)
a.legend(loc="upper left")

ax["trace"].plot(samples[:300, 0], lw=1, color="C1")
ax["trace"].set(title="x in the first 300 sweeps (flat stretches = slow mixing)", xlabel="sweep", ylabel="x")
ax["acf"].bar(range(MAX_LAG + 1), acf, 0.7, color="C2", label="measured")
if TARGET == "gauss":                  # for this target x is an AR(1) series with coefficient rho²
    ax["acf"].plot(RHO ** (2 * np.arange(MAX_LAG + 1)), "k.", ms=4, label="theory: ρ^(2·lag)")
ax["acf"].set(title="autocorrelation of x (fast decay = good mixing)", xlabel="lag (sweeps)",
              ylim=(-0.25, 1.02))
ax["acf"].legend()

print(f"sweeps                        {len(samples)}")
print(f"mean of x                     {samples[:, 0].mean():.3f}   (exact: 0)")
exact = f"   (exact: {(1 + RHO**2) / (1 - RHO**2):.1f})" if TARGET == "gauss" else ""
print(f"integrated autocorr. time τ   {tau:.1f}{exact}")
print(f"effective sample size n/τ     {len(samples) / tau:.0f}")
print(f"sign changes of x             {(np.diff(np.sign(samples[:, 0])) != 0).sum()}")
plt.show()
