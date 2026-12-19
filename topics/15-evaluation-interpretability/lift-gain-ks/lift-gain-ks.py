"""Lift, gain charts & KS statistic.

Ranks customers by a simulated response score, then counts how many responders
are reached at every depth of the list: gains, lift, KS, AUC and Gini.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# --- knobs (same as on the page) ---------------------------------------
RESPONSE_RATE = 0.05  # share of customers who respond, 0.01 .. 0.3
SEPARATION = 1.5      # distance between the scores of responders and the others (0 = random model)
DEPTH = 0.2           # share of the list we can contact
CUSTOMERS = 6000
SEED = 11


def simulate(rng):
    responds = (rng.random(CUSTOMERS) < RESPONSE_RATE).astype(int)
    return responds, rng.normal(SEPARATION * responds, 1)


# --- compute ------------------------------------------------------------
y, score = simulate(np.random.default_rng(SEED))
ranked = y[np.argsort(-score)]                        # best score first
responders = ranked.sum()
rate = responders / CUSTOMERS

# position k in these arrays = "the first k customers of the list were contacted"
depth = np.arange(CUSTOMERS + 1) / CUSTOMERS
gain = np.r_[0, np.cumsum(ranked)] / responders                    # share of responders reached (TPR)
wasted = np.r_[0, np.cumsum(1 - ranked)] / (CUSTOMERS - responders)  # share of the others reached (FPR)

ks_at = np.argmax(gain - wasted)
ks = gain[ks_at] - wasted[ks_at]
auc = gain[1:][ranked == 0].mean()                    # per non-responder: share of responders above
k = round(DEPTH * CUSTOMERS)
lift = gain[k] / depth[k]
cuts = np.round(np.linspace(0, CUSTOMERS, 11)).astype(int)
decile_lift = np.diff(gain[cuts]) / 0.1               # each tenth of the list on its own

# Gini from the chart itself: area between model and random / area between perfect and random
area_model = np.trapezoid(gain, depth) - 0.5
area_perfect = (1 - rate) / 2
gini = area_model / area_perfect

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8.5), layout="constrained", sharex=True,
                                  height_ratios=[1.2, 1])
top.plot(depth, gain, lw=2.4, label="gains: share of responders reached")
top.plot(depth, wasted, lw=1.8, label="share of non-responders reached")
top.plot([0, rate, 1], [0, 1, 1], "--", color="C2", label="perfect model")
top.plot([0, 1], [0, 1], "--", color="0.6", lw=1.2, label="random order")
top.annotate("", (depth[ks_at], gain[ks_at]), (depth[ks_at], wasted[ks_at]),
             arrowprops=dict(arrowstyle="<->", color="C6", lw=1.8, shrinkA=0, shrinkB=0))
top.text(depth[ks_at] + 0.015, (gain[ks_at] + wasted[ks_at]) / 2, f"KS = {ks:.2f}", color="C6", weight="bold")
top.plot(DEPTH, gain[k], "o", color="C0", ms=8)
top.set(title="cumulative gains chart", ylabel="cumulative share reached", ylim=(0, 1.02), xlim=(0, 1))
top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
top.legend(loc="lower right")

start = round(0.03 * CUSTOMERS)                       # the first few customers alone are too noisy
bottom.bar(np.arange(10) / 10 + 0.05, decile_lift, 0.096, color="C0", alpha=0.35,
           label="lift of each tenth of the list")
bottom.plot(depth[start:], gain[start:] / depth[start:], lw=2.2, label="cumulative lift down to this depth")
bottom.axhline(1, ls="--", color="0.6", lw=1.2, label="random = 1")
ceiling_visible = 1 / rate < 1.25 * max(decile_lift.max(), lift)
if ceiling_visible:
    bottom.axhline(1 / rate, ls="--", color="C2", lw=1.4, label="ceiling 1/π")
bottom.plot(DEPTH, lift, "o", color="C0", ms=8)
bottom.set(title="lift chart", xlabel="share of the list contacted (sorted by score)", ylabel="lift",
           ylim=(0, 1.4 / rate if ceiling_visible else None))
bottom.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
bottom.legend()
for a in (top, bottom):
    a.axvline(DEPTH, color="k", lw=1, ls=":")

print(f"contacted               {k} ({DEPTH:.0%})")
print(f"responders reached      {gain[k]:.1%}")
print(f"lift at this depth      {lift:.2f}   (best possible anywhere: 1/π = {1 / rate:.1f})")
print(f"response rate in slice  {ranked[:k].mean():.1%}   (overall {rate:.1%})")
print(f"top-decile lift         {decile_lift[0]:.2f}")
print(f"KS                      {ks:.3f} at depth {depth[ks_at]:.0%}")
print(f"AUC                     {auc:.3f}")
print(f"Gini from the chart     {gini:.3f}   (2·AUC − 1 = {2 * auc - 1:.3f})")
plt.show()
