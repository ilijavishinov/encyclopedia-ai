"""Online evaluation of an LLM product: an A/B test with a guardrail.

Simulates 14 days of traffic for the current version A and the new version B, follows three
metrics with their confidence intervals, and applies a decision rule fixed in advance.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LIFT = 2.0        # true quality lift of B, in points of satisfied users (-3 to 5)
LATENCY = 15      # change of B's latency in % (-20 to 40)
FEEDBACK = 2.0    # % of happy users who press thumbs up (0.5-10); unhappy users react 3 times as often
USERS = 3000      # users per arm per day (500-20000)
SEED = 0
DAYS = 14
TOLERANCE = 0.10  # guardrail: the p95 latency may rise by at most 10%

SATISFIED_A = 0.70                       # share of users that A satisfies
MEDIAN_SECONDS, SPREAD = 1.5, 0.5        # latency is lognormal
rng = np.random.default_rng(SEED)


def traffic(satisfied_rate, median_seconds):
    """Running totals of everything we log for one arm, after each day."""
    happy = rng.binomial(USERS, satisfied_rate, DAYS)
    unhappy = USERS - happy
    thumbs_up = rng.binomial(happy, FEEDBACK / 100)
    thumbs_down = rng.binomial(unhappy, min(1, 3 * FEEDBACK / 100))
    regenerated = rng.binomial(happy, 0.04) + rng.binomial(unhappy, 0.50)
    seconds = np.exp(rng.normal(np.log(median_seconds), SPREAD, (DAYS, USERS)))
    total = np.cumsum([np.full(DAYS, USERS), thumbs_up, thumbs_up + thumbs_down, regenerated], axis=1)
    return *total, seconds


def rate(events, n):
    """A share and its standard error."""
    p = events / n
    return p, np.sqrt(p * (1 - p) / n)


def p95(seconds):
    """95th percentile after each day. Its standard error comes from the neighbouring order statistics."""
    estimate, error = [], []
    for day in range(1, DAYS + 1):
        x = seconds[:day].ravel()
        step = np.sqrt(0.95 * 0.05 / x.size)            # sampling error of the share of values below p95
        low, mid, high = np.quantile(x, [0.95 - step, 0.95, 0.95 + step])
        estimate.append(mid)
        error.append((high - low) / 2)
    return np.array(estimate), np.array(error)


def relative_change(a, b):
    """B / A - 1 with a 95% interval, from (estimate, standard error) of both arms."""
    (mean_a, se_a), (mean_b, se_b) = a, b
    change = mean_b / mean_a - 1
    half = 1.96 * np.hypot(se_a, se_b) / mean_a
    return np.array([change, change - half, change + half])


def decide(regenerate, latency):
    """The rule: ship only if the primary metric improves and the guardrail holds, both with confidence."""
    if latency[2] >= TOLERANCE:
        breached = latency[1] >= TOLERANCE
        return "don't ship: latency guardrail breached" if breached else "keep testing: latency unclear"
    if regenerate[1] > 0:
        return "ship: primary metric up, guardrail OK"
    if regenerate[2] < 0:
        return "don't ship: primary metric worse"
    return "keep testing: primary metric inconclusive"


# --- compute ------------------------------------------------------------
users, up_a, rated_a, regen_a, seconds_a = traffic(SATISFIED_A, MEDIAN_SECONDS)
users, up_b, rated_b, regen_b, seconds_b = traffic(SATISFIED_A + LIFT / 100,
                                                   MEDIAN_SECONDS * (1 + LATENCY / 100))
change = relative_change(rate(regen_a, users), rate(regen_b, users))
metrics = {
    "regenerations avoided (primary)": (-change[[0, 2, 1]], "C2"),       # fewer is better: flip the sign
    "thumbs-up share": (relative_change(rate(up_a, rated_a), rate(up_b, rated_b)), "C0"),
    "p95 latency (guardrail)": (relative_change(p95(seconds_a), p95(seconds_b)), "C1"),
}
final = {name: values[:, -1] for name, (values, _) in metrics.items()}
regenerate, _, latency = final.values()
decision = decide(regenerate, latency)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7), height_ratios=[1.6, 1], layout="constrained")
days = np.arange(1, DAYS + 1)
for row, (name, (values, color)) in enumerate(metrics.items()):
    mean, low, high = 100 * values
    top.plot(days, mean, color=color, lw=2, label=name)
    top.fill_between(days, low, high, color=color, alpha=0.16)
    bottom.plot([low[-1], high[-1]], [row, row], color=color, lw=5, solid_capstyle="butt")
    bottom.plot(mean[-1], row, "o", color=color, ms=9)
top.axhline(0, color="0.4", lw=1)
top.axhline(100 * TOLERANCE, color="C1", ls="--", label="latency tolerance")
top.set(title="the intervals narrow as traffic comes in", xlabel="day of the experiment",
        ylabel="B vs A (% change, band: 95% CI)", xlim=(1, DAYS), ylim=(-45, 45))
top.legend(loc="lower right", ncols=2)
bottom.axvline(0, color="0.4", lw=1)
bottom.fill_betweenx([1.5, 2.5], 100 * TOLERANCE, 45, color="C7", alpha=0.12, label="guardrail breach")
bottom.set(title=decision, xlabel=f"day {DAYS}: change with 95% CI (%)", xlim=(-25, 45), ylim=(2.5, -0.5))
bottom.set_yticks(range(3), list(metrics))
bottom.legend(loc="upper right")

for name, (mean, low, high) in final.items():
    print(f"{name:<33}{mean:+6.1%}  [{low:+.1%}, {high:+.1%}]")
print(f"{'sessions with explicit feedback':<33}{rated_a[-1] / users[-1]:6.1%}")
print(f"decision: {decision}")
plt.show()
