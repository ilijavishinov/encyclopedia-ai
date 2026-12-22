"""Model monitoring: which signal notices first that the model has become worse?

A trouble grows from week 15 to 20. The true answers arrive late; meanwhile there is the model's own
confidence and a small weekly audit. The scores are also computed for one small group.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

# --- knobs (same as on the page) ---------------------------------------
TROUBLE = "harder"    # harder (cases), rule (changes), group (one group breaks), nothing
SIZE = 0.6            # size of the trouble, 0 to 1
DELAY = 12            # weeks until the true answers arrive
AUDIT = 100           # cases labelled by hand each week
GROUP = 0.10          # share of the small group
CASES = 2000          # cases per week
SEED = 1

WEEKS, START, RAMP, SLOPE = 52, 15, 5, 2.0


def week(size, n, rng):
    """Is the fixed model right, how sure is it, and which cases belong to the small group?"""
    x = rng.normal(0, 1.5 * (1 - 0.7 * size if TROUBLE == "harder" else 1), n)
    small = rng.random(n) < GROUP
    logit = SLOPE * (x - 1.5 * size) if TROUBLE == "rule" else SLOPE * x
    if TROUBLE == "group":
        logit = np.where(small, (1 - 2 * size) * logit, logit)
    yes = rng.random(n) < expit(logit)                         # the truth
    p = expit(SLOPE * x)                                       # what the model says
    return (x > 0) == yes, np.maximum(p, 1 - p), small


def first_alarm(score, limit, delay):
    """Two weeks in a row below the limit after the trouble began."""
    low = (score < limit) & (weeks > START)
    hit = np.flatnonzero(low[1:] & low[:-1])
    when = weeks[hit[0] + 1] + delay if len(hit) else WEEKS + 1
    return f"week {when}" if when <= WEEKS else "never"


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
weeks = np.arange(1, WEEKS + 1)
sizes = SIZE * np.clip((weeks - START) / RAMP, 0, 1)
true, sure, audit, large, small = np.zeros((5, WEEKS))
for i, s in enumerate(sizes):
    true[i] = week(s, 300_000, np.random.default_rng(0))[0].mean()     # nearly exact
    right, confidence, group = week(s, CASES, rng)
    sure[i], large[i], small[i] = confidence.mean(), right[~group].mean(), right[group].mean()
    audit[i] = week(s, AUDIT, rng)[0].mean()
answers = GROUP * small + (1 - GROUP) * large


def limit(n):
    """A healthy week falls below this only 1% of the time."""
    return true[0] - 2.33 * np.sqrt(true[0] * (1 - true[0]) / n)


# --- draw ---------------------------------------------------------------
known = weeks + DELAY <= WEEKS
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained", sharex=True)
top.scatter(weeks, audit, s=14, color="C3", label=f"audit of {AUDIT} cases")
top.plot(weeks, true, "k--", label="true accuracy (unknown then)")
top.plot(weeks, sure, color="C2", lw=2, label="estimated from confidence")
top.plot(weeks[known] + DELAY, answers[known], color="C0", lw=2, label="all true answers, late")
top.set(title=f"trouble: {TROUBLE}, size {SIZE}", ylabel="accuracy")
bottom.plot(weeks[known] + DELAY, large[known], color="C6", lw=2, label=f"large group ({1 - GROUP:.0%})")
bottom.plot(weeks[known] + DELAY, small[known], color="C1", lw=2, label=f"small group ({GROUP:.0%})")
bottom.axhline(limit(CASES * GROUP), color="C1", ls="--", lw=1, label="alarm limit of the small group")
bottom.set(title="score by group, when the true answers arrive", xlabel="week", ylabel="accuracy")
for ax in (top, bottom):
    ax.axvspan(START, WEEKS + 0.5, color="C3", alpha=0.08)
    ax.legend(loc="lower left", fontsize=9)

print(f"true accuracy: {true[0]:.1%} at the start, {true[-1]:.1%} at the end")
signals = [("confidence", sure, CASES, 0), ("audit", audit, AUDIT, 0),
           ("all answers", answers, CASES, DELAY), ("small group", small, CASES * GROUP, DELAY)]
for name, score, n, delay in signals:
    print(f"alarm from {name:12s} {first_alarm(score, limit(n), delay)}")
plt.show()
