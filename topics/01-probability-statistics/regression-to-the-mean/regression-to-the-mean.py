"""Regression to the mean: extreme first readings are followed by less extreme ones.

Simulates blood pressure at two visits as a stable level plus fresh luck, selects the most extreme first readings,
and compares the before-after change with the theory and with a randomized control group.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
RHO = 0.5          # test-retest correlation (share of variance that is the person's real level), 0 .. 1
SIDE = "top"       # "top" (highest first readings) or "bottom"
SHARE = 0.10       # share of people selected, 0.01 .. 0.5
EFFECT = 0.0       # real treatment effect on the second reading, mmHg (-15 .. 5)
CONTROL = False    # randomize half of the selected to an untreated control group
N = 2000           # people measured
MU, SD = 130.0, 15.0   # mean and spread of one reading (mmHg)
SEED = 1

rng = np.random.default_rng(SEED)
level, luck1, luck2 = rng.normal(size=(3, N))
coin = rng.random(N) < 0.5
x1 = MU + SD * (np.sqrt(RHO) * level + np.sqrt(1 - RHO) * luck1)      # first visit
x2 = MU + SD * (np.sqrt(RHO) * level + np.sqrt(1 - RHO) * luck2)      # second visit, fresh luck

k = max(1, round(N * SHARE))
order = np.argsort(-x1 if SIDE == "top" else x1)
selected = np.zeros(N, bool)
selected[order[:k]] = True
treated = selected & (coin if CONTROL else True)
control = selected & ~coin if CONTROL else np.zeros(N, bool)
x2 = x2 + EFFECT * treated

# theory: the selected group sits sigma * phi(z) / q from the mean; the share (1 - rho) of that was luck
z = stats.norm.ppf(1 - SHARE)
theory = (-1 if SIDE == "top" else 1) * (1 - RHO) * SD * stats.norm.pdf(z) / SHARE
change_t = x2[treated].mean() - x1[treated].mean()
change_c = x2[control].mean() - x1[control].mean() if CONTROL else np.nan

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1.2, 1], layout="constrained")
ax.scatter(x1[~selected], x2[~selected], s=4, color="0.6", alpha=0.35, label="everyone else")
ax.scatter(x1[treated], x2[treated], s=8, color="C1", label="selected, treated" if CONTROL else "selected")
if CONTROL:
    ax.scatter(x1[control], x2[control], s=8, color="C0", label="selected, control")
grid = np.array([60, 200])
ax.plot(grid, grid, "k--", lw=1, label="no change (x = y)")
ax.plot(grid, MU + RHO * (grid - MU), color="C6", lw=2, label="best guess: 130 + ρ (x − 130)")
ax.annotate("", (x1[treated].mean(), x2[treated].mean()), (x1[treated].mean(), x1[treated].mean()),
            arrowprops=dict(arrowstyle="->", lw=2))
ax.set(xlim=(80, 180), ylim=(80, 180), xlabel="first visit (mmHg)", ylabel="second visit (mmHg)",
       title=f"ρ = {RHO}, {SIDE} {SHARE:.0%} selected")
ax.set_aspect("equal")
ax.legend(loc="upper left", fontsize=8)

groups = [("treated" if CONTROL else "selected", treated, "C1")] + ([("control", control, "C0")] if CONTROL else [])
for name, g, c in groups:
    m = [x1[g].mean(), x2[g].mean()]
    bx.plot([1, 2], m, "o-", color=c, lw=3, ms=8, label=f"{name}: {m[1] - m[0]:+.1f}")
bx.axhline(MU, color="0.6", ls="--", lw=1, label="population mean")
bx.set(xticks=[1, 2], xticklabels=["first visit", "second visit"], xlim=(0.7, 2.3), ylabel="group mean (mmHg)",
       title="before-after change of the selected")
bx.legend()

print(f"selected people          {k}")
print(f"change of the {'treated ' if CONTROL else 'selected'}   {change_t:+.1f} mmHg (theory without treatment {theory:+.1f})")
if CONTROL:
    print(f"change of the control    {change_c:+.1f} mmHg")
    print(f"estimated effect         {change_t - change_c:+.1f} mmHg (real {EFFECT:+.1f})")
print(f"spread at visits 1 and 2 {x1.std():.1f} and {x2.std():.1f}")
plt.show()
