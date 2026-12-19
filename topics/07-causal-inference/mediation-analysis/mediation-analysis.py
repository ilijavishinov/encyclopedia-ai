"""Mediation analysis.

A randomized tutoring app (T) changes test scores (Y). How much of the effect
runs through extra practice (M), and how much does not?
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
A = 1.0          # T -> M: extra hours of practice
B = 0.8          # M -> Y: points per hour of practice
DIRECT = 0.5     # T -> Y, not through practice
INTERACTION = 0  # extra points per hour when using the app
RHO = 0.0        # hidden M-Y confounding: correlation between the two noise terms
N = 300
BOOTSTRAPS = 2000
SEED = 1


def simulate(rng):
    t = rng.random(N) < 0.5
    noise_m, other = rng.normal(size=(2, N))
    noise_y = RHO * noise_m + np.sqrt(1 - RHO**2) * other     # e.g. motivation raises both
    m = 3 + A * t + noise_m
    y = 10 + DIRECT * t + (B + INTERACTION * t) * (m - 3) + noise_y
    return t, m, y


def line(m, y):
    """Least-squares line of y on m: slope, intercept."""
    slope = np.cov(m, y)[0, 1] / m.var(ddof=1)
    return slope, y.mean() - slope * m.mean()


def decompose(t, m, y):
    """Split the total effect with one fitted line per group."""
    (b0, i0), (b1, i1) = line(m[~t], y[~t]), line(m[t], y[t])
    m0, m1 = m[~t].mean(), m[t].mean()
    direct = (i1 + b1 * m0) - (i0 + b0 * m0)       # switch the app on, keep practice as it was
    indirect = b1 * (m1 - m0)                      # app on, practice moves from m0 to m1
    return direct, indirect


def sobel_se(t, m, y):
    """Standard error of the product (m1 - m0) * b1 from the delta method."""
    b1, i1 = line(m[t], y[t])
    a = m[t].mean() - m[~t].mean()
    var_a = m[t].var(ddof=1) / t.sum() + m[~t].var(ddof=1) / (~t).sum()
    residual = y[t] - i1 - b1 * m[t]
    var_b = residual @ residual / (t.sum() - 2) / np.sum((m[t] - m[t].mean()) ** 2)
    return np.sqrt(b1**2 * var_a + a**2 * var_b)


def indirect_if(rho, t, m, y):
    """Indirect effect if the hidden correlation between the noise terms were rho (Imai et al. 2010)."""
    a = m[t].mean() - m[~t].mean()
    r = np.corrcoef(m[t], y[t])[0, 1]
    ratio = y[t].std() / m[t].std()
    return a * ratio * (r - rho * np.sqrt((1 - r**2) / (1 - rho**2)))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
t, m, y = simulate(rng)
direct, indirect = decompose(t, m, y)
total = y[t].mean() - y[~t].mean()
boot = []
for _ in range(BOOTSTRAPS):
    rows = rng.integers(0, N, N)
    boot.append(decompose(t[rows], m[rows], y[rows])[1])
low, high = np.percentile(boot, [2.5, 97.5])
se = sobel_se(t, m, y)
true_indirect = A * (B + INTERACTION)
rhos = np.linspace(-0.85, 0.85, 86)
curve = indirect_if(rhos, t, m, y)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["boot", "rho"]], figsize=(9.5, 8),
                             height_ratios=[1.4, 1], layout="constrained")
span = np.array([m.min(), m.max()])
for group, color, name in [(~t, "C0", "without the app"), (t, "C1", "with the app")]:
    slope, intercept = line(m[group], y[group])
    ax["data"].scatter(m[group], y[group], s=12, alpha=0.4, lw=0, color=color)
    ax["data"].plot(span, intercept + slope * span, color=color, lw=2, label=name)
m0, m1, start = m[~t].mean(), m[t].mean(), y[~t].mean()
ax["data"].plot([m0, m0], [start, start + direct], color="C6", lw=6, solid_capstyle="butt",
                label=f"direct effect {direct:.2f}")
ax["data"].plot([m1, m1], [start + direct, start + total], color="C2", lw=6, solid_capstyle="butt",
                label=f"effect through practice {indirect:.2f}")
ax["data"].plot([m0, m1], [start + direct] * 2, color="0.5", ls=":")
ax["data"].set(title=f"total effect {total:.2f} = direct + indirect",
               xlabel="hours of practice M", ylabel="score Y")
ax["data"].legend()

grid = np.linspace(indirect - 4 * se, indirect + 4 * se, 200)
ax["boot"].hist(boot, 50, density=True, color="C2", alpha=0.5, label="bootstrap")
ax["boot"].plot(grid, np.exp(-((grid - indirect) / se) ** 2 / 2) / se / np.sqrt(2 * np.pi), color="C7",
                label="Sobel (normal)")
for limit in (low, high):
    ax["boot"].axvline(limit, color="C2", lw=1.5)
ax["boot"].axvline(true_indirect, color="k", ls="--", label="truth")
ax["boot"].set(title="uncertainty of the indirect effect", xlabel="indirect effect", ylabel="density")
ax["boot"].legend()

ax["rho"].plot(rhos, curve, color="C2", label="implied indirect effect")
ax["rho"].axhline(true_indirect, color="k", ls="--", label="truth")
ax["rho"].plot(0, indirect, "o", color="C2", ms=8, label="usual analysis (ρ = 0)")
ax["rho"].plot(RHO, np.interp(RHO, rhos, curve), "o", color="C7", label=f"with the real ρ = {RHO:g}")
ax["rho"].axhline(0, color="0.6", lw=1)
ax["rho"].set(title="sensitivity to hidden confounding", xlabel="assumed correlation ρ")
ax["rho"].legend()

print(f"{'':<22}truth  estimate")
print(f"{'total effect':<22}{DIRECT + true_indirect:5.2f}  {total:5.2f}")
print(f"{'direct effect':<22}{DIRECT:5.2f}  {direct:5.2f}")
print(f"{'indirect effect':<22}{true_indirect:5.2f}  {indirect:5.2f}")
print(f"95% interval for the indirect effect: bootstrap {low:.2f} to {high:.2f}, "
      f"Sobel {indirect - 1.96 * se:.2f} to {indirect + 1.96 * se:.2f}")
print(f"share mediated: {indirect / total:.0%}")
zero = rhos[np.abs(curve).argmin()]
print(f"the indirect effect would vanish if ρ were about {zero:.2f}")
plt.show()
