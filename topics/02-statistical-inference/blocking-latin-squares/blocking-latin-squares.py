"""Blocking and Latin squares: cancelling nuisance variation by design.

Grows wheat varieties on a field whose soil changes along the rows and the columns,
and compares three ways to lay them out with the analysis of variance.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

# --- knobs (same as on the page) ---------------------------------------
DESIGN = "Latin square"   # design shown on the field: fully random, row blocks, Latin square
T = 6                     # number of varieties; the field has T x T plots
ROW_TREND = 12.0          # soil difference between the first and last row
COLUMN_TREND = 12.0       # soil difference between the first and last column
SPREAD = 6.0              # true difference between the worst and the best variety
SEED = 1
HARVESTS = 1000

NOISE = 2.0               # plot-to-plot noise that no design can remove
DESIGNS = ["fully random", "row blocks", "Latin square"]
rng = np.random.default_rng(SEED)
centred = np.linspace(-0.5, 0.5, T)
soil = 50 - ROW_TREND * centred[:, None] - COLUMN_TREND * centred[None, :]
variety_effect = SPREAD * centred


def layout(design):
    """T x T array with the variety number grown on each plot."""
    if design == "fully random":
        return rng.permutation(np.repeat(np.arange(T), T)).reshape(T, T)
    if design == "row blocks":                       # every variety once per row
        return np.array([rng.permutation(T) for _ in range(T)])
    row, column, name = (rng.permutation(T) for _ in range(3))
    return name[(row[:, None] + column[None, :]) % T]   # shuffled cyclic square


def anova(y, plan, design):
    """Split the total variation into varieties, rows, columns and what is left over."""
    grand = y.mean()
    means = np.array([y[plan == k].mean() for k in range(T)])
    between = lambda group_means: T * ((group_means - grand) ** 2).sum()
    parts = {"varieties": between(means),
             "rows": between(y.mean(1)) if design != "fully random" else 0.0,
             "columns": between(y.mean(0)) if design == "Latin square" else 0.0}
    parts["unexplained"] = ((y - grand) ** 2).sum() - sum(parts.values())
    df = {"fully random": T * (T - 1), "row blocks": (T - 1) ** 2, "Latin square": (T - 1) * (T - 2)}[design]
    error = parts["unexplained"] / df                # variance estimate used to judge the varieties
    F = parts["varieties"] / (T - 1) / error
    return dict(parts=parts, means=means - grand, df=df, error=error, F=F, p=f_dist.sf(F, T - 1, df))


def harvest(design):
    plan = layout(design)
    y = soil + variety_effect[plan] + rng.normal(0, NOISE, (T, T))
    return plan, y, anova(y, plan, design)


# --- compute ------------------------------------------------------------
plan, y, result = harvest(DESIGN)
shares, detected = {}, {}
for design in DESIGNS:
    results = [harvest(design)[2] for _ in range(HARVESTS)]
    shares[design] = {k: np.mean([r["parts"][k] / sum(r["parts"].values()) for r in results])
                      for k in result["parts"]}
    detected[design] = np.mean([r["p"] < 0.05 for r in results])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["field", "means"], ["bars", "bars"]], figsize=(9, 7.5),
                             height_ratios=[1.7, 1], layout="constrained")
ax["field"].imshow(y)
for i in range(T):
    for j in range(T):
        ax["field"].text(j, i, f"{chr(65 + plan[i, j])}\n{y[i, j]:.0f}", ha="center", va="center", fontsize=9,
                         color="white" if y[i, j] > y.mean() else "black")
ax["field"].set(title=f"{DESIGN}: variety and yield", xticks=[], yticks=[],
                xlabel="sun → shade", ylabel="dry ← wet")
ax["field"].grid(False)

half_width = t_dist.ppf(0.975, result["df"]) * np.sqrt(result["error"] / T)
ax["means"].errorbar(range(T), result["means"], half_width, fmt="o", color="C0", lw=2,
                     label="estimate, 95% interval")
ax["means"].plot(range(T), variety_effect, "_", color="C2", ms=22, mew=3, label="truth")
ax["means"].axhline(0, color="0.5", lw=1)
ax["means"].set_xticks(range(T), [chr(65 + k) for k in range(T)])
ax["means"].set(title="variety effects", ylabel="yield compared with the average")
ax["means"].legend(loc="lower right")

for row, design in enumerate(DESIGNS[::-1]):
    left = 0
    for (name, share), color in zip(shares[design].items(), ["C2", "C0", "C6", "C7"]):
        ax["bars"].barh(row, share, left=left, color=color, alpha=0.8, height=0.65,
                        label=name if row == 0 else None)
        left += share
    ax["bars"].text(1.02, row, f"detected in {detected[design]:.0%}", va="center")
ax["bars"].set_yticks(range(3), DESIGNS[::-1])
ax["bars"].set(title=f"average share of the total variation ({HARVESTS} harvests)", xlim=(0, 1.25))
ax["bars"].set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax["bars"].grid(False)
ax["bars"].legend(ncols=4, loc="upper center", bbox_to_anchor=(0.4, -0.12))

print(f"this trial ({DESIGN})")
print(f"  error SD per plot      {np.sqrt(result['error']):.2f}   (true noise {NOISE:.0f})")
print(f"  F = {result['F']:.2f} with {T - 1} and {result['df']} degrees of freedom, p = {result['p']:.2g}")
print(f"  95% half-width         {half_width:.2f}")
print("chance to detect the variety differences")
for design in DESIGNS:
    left_over = shares[design]["unexplained"]
    print(f"  {design:<22} {detected[design]:.0%}   (unexplained variation {left_over:.0%})")
plt.show()
