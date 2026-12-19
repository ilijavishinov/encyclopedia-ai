"""Simpson's paradox: when the groups and the total disagree.

Top: two kidney-stone treatments whose pooled success rates reverse the per-group comparison.
Bottom: the same effect for slopes, where the pooled trend has the opposite sign of every group's.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
A_EASY = 81 / 87   # success rates: cured / patients (kidney stones, Charig et al. 1986)
A_HARD = 192 / 263
B_EASY = 234 / 270
B_HARD = 55 / 80
A_MIX = 263 / 350  # share of each treatment's patients who are hard cases
B_MIX = 80 / 350
SLOPE = -0.6       # slope of y on x inside each group (-1.5 to 1.5)
SHIFT = 2.0        # shift between the groups along the diagonal (0 to 3)
NOISE = 0.4        # noise in y (0.1 to 1)
SEED = 4


def pooled(easy, hard, share_hard):
    """An overall rate is the average of the group rates, weighted by the mix of cases."""
    return (1 - share_hard) * easy + share_hard * hard


def line_fit(x, y):
    """Least squares for one line: slope and intercept."""
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return slope, y.mean() - slope * x.mean()


def points(difference):
    """Difference between two rates in percentage points."""
    return f"{100 * difference:+.1f} pts"


# --- compute: rates -----------------------------------------------------
rate_a, rate_b = pooled(A_EASY, A_HARD, A_MIX), pooled(B_EASY, B_HARD, B_MIX)
common = (A_MIX + B_MIX) / 2             # standardise: give both treatments the same mix of cases
std_a, std_b = pooled(A_EASY, A_HARD, common), pooled(B_EASY, B_HARD, common)
gap_easy, gap_hard, gap = A_EASY - B_EASY, A_HARD - B_HARD, rate_a - rate_b
real_effect = pooled(gap_easy, gap_hard, A_MIX)
mix_effect = (B_MIX - A_MIX) * (B_EASY - B_HARD)          # real_effect + mix_effect = gap
rates_reverse = gap_easy * gap_hard > 0 and gap_easy * gap < 0

# --- compute: slopes ----------------------------------------------------
rng = np.random.default_rng(SEED)
group = np.repeat([0, 1, 2], 60)
centre = (group - 1) * SHIFT
x = centre + rng.normal(0, 0.6, 180)
y = centre + SLOPE * (x - centre) + rng.normal(0, NOISE, 180)
pooled_slope, pooled_start = line_fit(x, y)
fits = [line_fit(x[group == g], y[group == g]) for g in range(3)]
design = np.c_[x, np.eye(3)[group]]      # regression on x plus one indicator column per group
adjusted_slope = np.linalg.lstsq(design, y)[0][0]

# --- draw ---------------------------------------------------------------
fig, ((mix, bars), (cloud, slopes)) = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
for name, easy, hard, share, own, std, color in [("A", A_EASY, A_HARD, A_MIX, rate_a, std_a, "C0"),
                                                 ("B", B_EASY, B_HARD, B_MIX, rate_b, std_b, "C1")]:
    mix.plot([0, 1], [easy, hard], color=color, label=f"treatment {name}, overall {own:.1%}")
    mix.plot(share, own, "o", color=color, ms=10)
    mix.plot(common, std, "o", color=color, ms=10, mfc="white", mew=2)
mix.plot([], [], "ko", mfc="white", mew=2, label="both at the common mix")
mix.axvline(common, color="0.6", ls=":")
mix.set(title="pooled rate = point on the line at its own mix", xlabel="share of hard cases",
        ylabel="success rate")
mix.margins(y=0.12)
mix.legend(loc="lower left", frameon=True, framealpha=0.9)

position = np.arange(4)
for offset, name, values, color in [(-0.2, "A", [A_EASY, A_HARD, rate_a, std_a], "C0"),
                                    (0.2, "B", [B_EASY, B_HARD, rate_b, std_b], "C1")]:
    drawn = bars.bar(position + offset, values, 0.38, color=color, label=name)
    bars.bar_label(drawn, fmt="{:.0%}", fontsize=8.5)
bars.set(title=f"A − B: pooled {points(gap)}, standardised {points(std_a - std_b)}", ylabel="success rate",
         xticks=position, xticklabels=["easy cases", "hard cases", "pooled", "standardised"], ylim=(0, 1.2))
bars.legend(loc="upper right", ncols=2)

colors = ["C0", "C2", "C6"]
for g, (slope, start) in enumerate(fits):
    gx = x[group == g]
    cloud.scatter(gx, y[group == g], s=12, color=colors[g], alpha=0.7, label=f"group {g + 1}")
    ends = np.array([gx.min(), gx.max()])
    cloud.plot(ends, start + slope * ends, color=colors[g], lw=2.2)
ends = np.array([x.min(), x.max()])
cloud.plot(ends, pooled_start + pooled_slope * ends, "k--", label="pooled fit (ignores groups)")
cloud.set(title="a trend inside groups vs pooled", xlabel="x", ylabel="y")
cloud.legend(loc="upper left")

values = [pooled_slope, *(slope for slope, _ in fits), adjusted_slope]
drawn = slopes.bar(range(5), values, 0.6, color=["0.75", *colors, "C3"])
slopes.bar_label(drawn, fmt="{:.2f}", fontsize=8.5, padding=3)
slopes.axhline(0, color="k", lw=0.8)
slopes.set(title="slope of y on x", xticks=range(5),
           xticklabels=["pooled", "group 1", "group 2", "group 3", "adjusted\nfor group"])
slopes.margins(y=0.15)

print(f"A - B, easy cases      {points(gap_easy)}")
print(f"A - B, hard cases      {points(gap_hard)}")
print(f"A - B, pooled          {points(gap)} = {points(real_effect)} real, {points(mix_effect)} mix effect")
print(f"A - B, standardised    {points(std_a - std_b)}   (both at {common:.0%} hard cases)")
print(f"reversal of the rates  {'yes: Simpson' if rates_reverse else 'no'}")
print(f"slopes                 pooled {pooled_slope:+.3f}, mean within groups {np.mean(values[1:4]):+.3f}, "
      f"adjusted {adjusted_slope:+.3f}")
plt.show()
