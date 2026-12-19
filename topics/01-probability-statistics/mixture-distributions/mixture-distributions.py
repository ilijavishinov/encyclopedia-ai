"""Mixture distributions: hidden groups in one population.

Mixes two normals, counts the humps, splits the variance into within- and between-group parts, and
uses Bayes' rule to guess which group each value came from.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SEPARATION = 2.5      # distance between the two means, in units of the first sd (0 to 6)
WEIGHT_2 = 0.5        # share of the population in component 2 (0.02 to 0.98)
WIDTH_RATIO = 1.0     # sd of component 2 / sd of component 1 (0.3 to 5)
LOG_DENSITY = False   # log axis, to see the tails
SHOW_NORMAL = True    # overlay one normal with the same mean and variance
SAMPLES = 2000
SEED = 8

weights = np.array([1 - WEIGHT_2, WEIGHT_2])
means = np.array([0, SEPARATION])
sds = np.array([1, WIDTH_RATIO])


def normal_pdf(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def parts(x):
    """w_k * f_k(x) for every component: one column each. Their sum is the mixture density."""
    return weights * normal_pdf(np.asarray(x)[:, None], means, sds)


def responsibilities(x):
    """Bayes' rule for the hidden label: P(component k | x)."""
    p = parts(x)
    return p / p.sum(1, keepdims=True)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
label = rng.choice(2, SAMPLES, p=weights)                    # stage 1: pick a group
x = rng.normal(means[label], sds[label])                     # stage 2: draw from that group
guess = responsibilities(x).argmax(1)

mean = weights @ means
within, between = weights @ sds**2, weights @ (means - mean) ** 2
variance = within + between                                  # law of total variance
shift = means - mean
kurtosis = weights @ (shift**4 + 6 * shift**2 * sds**2 + 3 * sds**4) / variance**2 - 3
sample_kurtosis = np.mean((x - x.mean()) ** 4) / x.var() ** 2 - 3

low, high = min(-4, SEPARATION - 4 * WIDTH_RATIO), max(4, SEPARATION + 4 * WIDTH_RATIO)
grid = np.linspace(low, high, 1500)
components = parts(grid)
density = components.sum(1)
is_mode = (density[1:-1] > density[:-2]) & (density[1:-1] >= density[2:])     # higher than both neighbours
modes = grid[1:-1][is_mode]
best_error = np.trapezoid(components.min(1), grid)           # even the best rule loses the overlap

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.5, 1], layout="constrained")
if not LOG_DENSITY:
    edges = np.linspace(low, high, 61)
    bars = np.array([np.histogram(x[label == k], edges)[0] for k in (0, 1)]) / (SAMPLES * np.diff(edges))
    top.stairs(bars[0], edges, fill=True, color="C0", alpha=0.3, label="samples of group 1")
    top.stairs(bars.sum(0), edges, baseline=bars[0], fill=True, color="C1", alpha=0.3,
               label="samples of group 2")
for k, name in enumerate(["w₁ · N(0, 1)", "w₂ · N(Δ, σ₂²)"]):
    top.plot(grid, components[:, k], "--", color=f"C{k}", label=name)
if SHOW_NORMAL:
    top.plot(grid, normal_pdf(grid, mean, np.sqrt(variance)), ":", color="0.4",
             label="one normal, same mean & variance")
top.plot(grid, density, "k", lw=2.4, label="mixture density")
top.plot(modes, density[1:-1][is_mode], "o", color="C7", label="modes")
top.set(title=f"Δ = {SEPARATION}, w₂ = {WEIGHT_2}, σ₂/σ₁ = {WIDTH_RATIO}: {len(modes)} mode(s)",
        ylabel="density", xlim=(low, high))
if LOG_DENSITY:
    top.set(yscale="log", ylim=(1e-5, 2 * density.max()))
top.legend(loc="upper left" if SEPARATION < 0.3 * (low + high) else "upper right")

r = responsibilities(grid)
shown = slice(0, 500)
height = responsibilities(x[shown])[:, 1] + rng.uniform(-0.02, 0.02, 500)   # jitter: fewer hidden dots
for k in (0, 1):
    bottom.plot(grid, r[:, k], color=f"C{k}", label=f"P(group {k + 1} | x)")
bottom.scatter(x[shown], height, s=9, color=np.array(["C0", "C1"])[label[shown]], alpha=0.6, zorder=3)
bottom.plot([], [], ".", color="0.4", label="samples, coloured by their true group")
bottom.set(title="which group did a value come from?", xlabel="x (in units of σ₁)", ylabel="responsibility",
           xlim=(low, high), ylim=(-0.05, 1.05))
bottom.legend(loc="center right")

print(f"modes               {len(modes)} at {modes.round(2) + 0.0}")
print(f"mean                {mean:.3f}   (sample {x.mean():.3f})")
print(f"variance            {variance:.2f} = {within:.2f} within + {between:.2f} between groups")
print(f"sample variance     {x.var():.2f}")
print(f"excess kurtosis     {kurtosis:.2f}   (sample {sample_kurtosis:.2f})")
print(f"best-rule mistakes  {best_error:.1%}   (sample {np.mean(guess != label):.1%})")
plt.show()
