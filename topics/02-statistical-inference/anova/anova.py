"""One-way ANOVA: do the groups really have different means?

Splits the variation of three groups into a part between the groups and a part
within them, and turns the ratio of the two into a p-value.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_distribution

# --- knobs (same as on the page) ---------------------------------------
SEPARATION = 0.6    # the true means are -SEPARATION, 0 and +SEPARATION
SD = 1.0            # spread inside each group
N = 12              # observations per group
REPEATS = 2000      # extra experiments, to see how often the test rejects
SEED = 3


def anova(x):
    """x has shape (..., groups, n). Returns SSB, SSW, F and the p-value."""
    groups, n = x.shape[-2:]
    group_means = x.mean(axis=-1)
    grand_mean = x.mean(axis=(-2, -1))
    between = n * ((group_means - grand_mean[..., None]) ** 2).sum(axis=-1)
    within = ((x - group_means[..., None]) ** 2).sum(axis=(-2, -1))
    df1, df2 = groups - 1, groups * (n - 1)
    F = (between / df1) / (within / df2)      # both estimate the noise variance if the true means are equal
    return between, within, F, f_distribution.sf(F, df1, df2)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
true_means = SEPARATION * np.array([-1, 0, 1])
x = true_means[:, None] + SD * rng.normal(size=(3, N))
ssb, ssw, F, p = anova(x)
repeats = true_means[:, None] + SD * rng.normal(size=(REPEATS, 3, N))
_, _, many_F, many_p = anova(repeats)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
grand_mean = x.mean()
left.axhline(grand_mean, color="k", ls="--", label="grand mean")
for g, values in enumerate(x):
    position = g + rng.uniform(-0.2, 0.2, N)
    left.vlines(position, values, values.mean(), color=f"C{g}", lw=0.8, alpha=0.5)
    left.plot(position, values, "o", ms=4.5, color=f"C{g}")
    left.hlines(values.mean(), g - 0.3, g + 0.3, color=f"C{g}", lw=3.5)
    left.annotate("", (g + 0.38, values.mean()), (g + 0.38, grand_mean),
                  arrowprops=dict(arrowstyle="->", lw=1.6))
left.set(title="arrows: between groups (SSB), thin lines: within (SSW)", ylabel="value",
         xlabel="thick bars = group means", xlim=(-0.5, 2.6))
left.set_xticks([0, 1, 2], ["group A", "group B", "group C"])
left.set_ylim(top=x.max() + 0.12 * np.ptp(x))    # room for the legend
left.legend(loc="upper left")

df1, df2 = 2, 3 * (N - 1)
end = max(6, 1.15 * F)
grid = np.linspace(0.01, end, 400)
density = f_distribution.pdf(grid, df1, df2)
right.hist(many_F, np.linspace(0, end, 50), weights=np.full(REPEATS, 49 / (end * REPEATS)), color="0.8",
           label=f"F of {REPEATS} new experiments")
right.plot(grid, density, "C3", lw=2.2, label=f"F({df1}, {df2}): no real difference")
right.fill_between(grid[grid >= F], density[grid >= F], color="C7", alpha=0.4, label=f"p-value = {p:.3g}")
right.axvline(F, color="C7", lw=2, label=f"observed F = {F:.2f}")
right.set(title="how surprising is the observed F?", xlabel="F", ylabel="density", xlim=(0, end))
right.legend()

print(f"SSB (between)     {ssb:.2f}\nSSW (within)      {ssw:.2f}")
print(f"SST (total)       {((x - grand_mean) ** 2).sum():.2f} = SSB + SSW")
print(f"F                 {F:.3f}\np-value           {p:.3g}")
print(f"η² = SSB / SST    {ssb / (ssb + ssw):.3f}")
print(f"new experiments   {np.mean(many_p < 0.05):.0%} of {REPEATS} have p < .05, mean F {many_F.mean():.1f}")
plt.show()
