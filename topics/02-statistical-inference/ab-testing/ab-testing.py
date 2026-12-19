"""A/B testing end to end: plan, check, read, decide.

Plans the sample size, simulates one experiment day by day, checks the traffic split,
and measures how often daily peeking declares a winner compared with one planned look.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm

# --- knobs (same as on the page) ---------------------------------------
BASELINE = 0.05      # conversion rate of version A
MIN_LIFT = 0.05      # smallest relative lift worth detecting (used for planning)
VISITORS = 6000      # visitors per day and arm
TRUE_LIFT = 0.05     # true lasting relative lift of B; try 0
NOVELTY = 0.0        # extra lift on day 1 that fades within about two weeks, e.g. 0.15
BUG = 0.0            # share of B's non-buyers lost before they are logged, e.g. 0.03
SEED = 1
TESTS = 2000         # simulated experiments for the peeking comparison

rng = np.random.default_rng(SEED)

# --- plan ---------------------------------------------------------------
z_sum = norm.ppf(0.975) + norm.ppf(0.80)                   # 5% significance, 80% power
needed = 2 * BASELINE * (1 - BASELINE) * z_sum**2 / (BASELINE * MIN_LIFT)**2
planned = int(np.ceil(needed / VISITORS / 7) * 7)           # whole weeks
days = np.arange(1, max(planned, 14) + 1)
true_lift = TRUE_LIFT + NOVELTY * np.exp(-(days - 1) / 7)

# --- one experiment -----------------------------------------------------
users_a = rng.binomial(2 * VISITORS, 0.5, len(days))        # a fair coin for every visitor
users_b = 2 * VISITORS - users_a
buyers_a = rng.binomial(users_a, BASELINE)
buyers_b = rng.binomial(users_b, BASELINE * (1 + true_lift))
logged_b = buyers_b + rng.binomial(users_b - buyers_b, 1 - BUG)

day_lift = (buyers_b / logged_b) / (buyers_a / users_a) - 1  # each day on its own
n_a, n_b = users_a.cumsum(), logged_b.cumsum()               # all data up to each day
p_a, p_b = buyers_a.cumsum() / n_a, buyers_b.cumsum() / n_b
lift = p_b / p_a - 1
relative_variance = (1 - p_a) / (p_a * n_a) + (1 - p_b) / (p_b * n_b)
lift_se = np.sqrt(relative_variance) * p_b / p_a
z = (p_b - p_a) / np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
srm_p = chi2.sf((n_a - n_b)**2 / (n_a + n_b), df=1)          # sample-ratio check

# --- many experiments: each day adds an independent normal step to the z-sum ---
rate_b = BASELINE * (1 + true_lift)
rate_b = rate_b / (rate_b + (1 - rate_b) * (1 - BUG))        # what the buggy log shows
daily_noise = np.sqrt((BASELINE * (1 - BASELINE) + rate_b * (1 - rate_b)) / VISITORS)
drift = (rate_b - BASELINE) / daily_noise


def running_z(drift):
    return (drift + rng.normal(size=(TESTS, len(days)))).cumsum(1) / np.sqrt(days)


# O'Brien-Fleming: strict early, about 1.96 at the end; c makes the total false-positive rate 5%
null = np.abs(running_z(0 * drift))[:, :planned] * np.sqrt(days[:planned] / planned)
c = np.quantile(null.max(1), 0.95)
paths = np.abs(running_z(drift))
peeker = np.maximum.accumulate(paths > 1.96, axis=1).mean(0)
fleming = np.maximum.accumulate(paths[:, :planned] > c * np.sqrt(planned / days[:planned]), axis=1).mean(0)
one_look = (paths[:, planned - 1] > 1.96).mean()

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained", height_ratios=[1.2, 1])
top.fill_between(days, lift - 1.96 * lift_se, lift + 1.96 * lift_se, color="C0", alpha=0.2)
top.plot(days, lift, "C0", lw=2.2, label="measured lift so far (95% interval)")
top.plot(days, day_lift, "o", color="C1", ms=4, label="each day alone")
top.plot(days, true_lift, "C2--", lw=2, label="true lift on that day")
crossed = np.flatnonzero(np.abs(z) > 1.96)
if len(crossed):
    top.plot(days[crossed[0]], lift[crossed[0]], "o", ms=13, mfc="none", mec="C7",
             label="a peeker stops here")
top.axhline(0, color="0.5", lw=1)
top.axvline(planned, color="k", lw=1, ls=":")
top.set(title="one experiment", xlabel="day", ylabel="lift of B over A")
top.yaxis.set_major_formatter("{x:.0%}")
top.legend(loc="lower right", ncols=2)

bottom.plot(days, peeker, "C7", lw=2.2, label="peek daily, stop at p < 0.05")
bottom.plot(days[:planned], fleming, "C6", lw=2.2, label="O'Brien–Fleming, daily looks")
bottom.plot(planned, one_look, "o", color="C0", ms=8, label="one look at the planned end")
bottom.axhline(0.05, color="0.5", lw=1, ls="--")
bottom.set(title=f"{TESTS} simulated experiments", xlabel="day", ylabel="declared significant",
           ylim=(0, None))
bottom.yaxis.set_major_formatter("{x:.0%}")
bottom.legend(loc="upper left")

end = planned - 1
low, high = lift[end] - 1.96 * lift_se[end], lift[end] + 1.96 * lift_se[end]
decision = ("STOP: fix the bug" if srm_p[end] < 0.001 else
            "ship B" if low > 0 else "keep A" if high < 0 else "not proven")
print(f"visitors needed per arm  {needed:,.0f}  ->  {planned} days")
print(f"lift at the planned end  {lift[end]:.1%}  [{low:.1%}, {high:.1%}]")
print(f"sample-ratio p-value     {srm_p[end]:.2g}")
print(f"decision                 {decision}")
print(f"declared significant     peeking {peeker[end]:.1%}, one look {one_look:.1%}, "
      f"O'Brien-Fleming {fleming[end]:.1%} (c = {c:.2f})")
plt.show()
