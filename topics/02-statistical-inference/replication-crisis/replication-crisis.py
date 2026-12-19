"""The replication crisis: a simulated scientific literature.

Thousands of studies test true and false ideas. Flexible analysis and publication bias
decide what gets printed; then every printed finding is repeated once, honestly.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as t_dist

# --- knobs (same as on the page) ---------------------------------------
TRUE_SHARE = 0.10      # share of tested ideas that are true
EFFECT = 0.5           # size of the true effects (Cohen's d)
N = 20                 # sample size per group (even)
OUTCOMES = 1           # outcomes measured; the best one is reported, e.g. 5
EXTRA_LOOKS = 0        # add 10 per group and test again if not significant, e.g. 2
SUBGROUPS = False      # also test two subgroups separately
PUBLISH_NULL = 0.0     # share of non-significant studies that get published
SEED = 3
STUDIES = 20000


def t_test(a, b):
    """Standardized difference and two-sided p-value along the last axis."""
    n = a.shape[-1]
    sd = np.sqrt((a.var(-1, ddof=1) + b.var(-1, ddof=1)) / 2)
    d = (b.mean(-1) - a.mean(-1)) / sd
    return d, 2 * t_dist.sf(np.abs(d) * np.sqrt(n / 2), 2 * n - 2)


def flexible_study(effect, rng):
    """Run one study per entry of effect and report its most convenient analysis."""
    largest = N + 10 * EXTRA_LOOKS
    shape = (len(effect), OUTCOMES, largest)
    a, b = rng.normal(size=shape), rng.normal(size=shape) + effect[:, None, None]
    best_d, best_p = np.zeros(len(effect)), np.ones(len(effect))
    for n in range(N, largest + 1, 10):              # look, and look again with more data
        parts = [slice(0, n)]
        if SUBGROUPS:                                # people alternate between the two subgroups
            parts += [slice(0, n, 2), slice(1, n, 2)]
        searching = best_p >= 0.05                   # a significant study is written up at once
        for part in parts:
            d, p = t_test(a[:, :, part], b[:, :, part])
            lucky = p.argmin(1)                      # the best of all outcomes
            d, p = d[np.arange(len(d)), lucky], p.min(1)
            better = searching & (p < best_p)
            best_d, best_p = np.where(better, d, best_d), np.where(better, p, best_p)
    return best_d, best_p


# --- simulate -----------------------------------------------------------
rng = np.random.default_rng(SEED)
true_idea = np.arange(STUDIES) < TRUE_SHARE * STUDIES
effect = np.where(true_idea, EFFECT, 0.0)
d, p = flexible_study(effect, rng)
significant = p < 0.05
printed = significant | (rng.random(STUDIES) < PUBLISH_NULL)

# one honest repetition of every study: twice the sample, one outcome, one test
again_d, again_p = t_test(rng.normal(size=(STUDIES, 2 * N)), rng.normal(size=(STUDIES, 2 * N)) + effect[:, None])
replicated = (again_p < 0.05) & (again_d * d > 0)

false_alarm_rate = significant[~true_idea].mean()
power = significant[true_idea].mean()
false_share = (~true_idea)[significant].mean()
predicted = false_alarm_rate * (1 - TRUE_SHARE) / (false_alarm_rate * (1 - TRUE_SHARE) + power * TRUE_SHARE)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["ideas", "ideas"], ["p", "again"]], figsize=(9, 7.5), layout="constrained")
shown = np.r_[np.flatnonzero(true_idea)[:round(600 * TRUE_SHARE)],
              np.flatnonzero(~true_idea)[:600 - round(600 * TRUE_SHARE)]]
column, row = np.arange(len(shown)) // 15, -(np.arange(len(shown)) % 15)
for is_true, is_found, color, label in [(True, True, "C0", "true idea, found"), (True, False, "0.45", "true idea, missed"),
                                        (False, True, "C7", "false idea, “significant”"),
                                        (False, False, "0.88", "false idea, nothing found")]:
    pick = (true_idea[shown] == is_true) & (significant[shown] == is_found)
    ax["ideas"].scatter(column[pick], row[pick], s=45 if is_found else 22, color=color, label=label)
ax["ideas"].set(title="600 tested ideas", xticks=[], yticks=[])
ax["ideas"].grid(False)
fig.legend(*ax["ideas"].get_legend_handles_labels(), loc="outside upper center", ncols=4)

ax["p"].hist([p[significant & ~true_idea], p[significant & true_idea]], np.linspace(0, 0.05, 11), stacked=True,
             color=["C7", "C0"], rwidth=0.9)
ax["p"].set(title="p-curve: significant p-values in print", xlabel="p-value", yticks=[])
pick = rng.permutation(np.flatnonzero(printed))[:500]
ax["again"].scatter(d[pick], again_d[pick], s=9, alpha=0.6, c=np.where(true_idea[pick], "C0", "C7"))
edge = np.abs(d[pick]).max() * 1.05
ax["again"].plot([-edge, edge], [-edge, edge], "--", color="0.5", lw=1, label="same size as the original")
ax["again"].axhline(0, color="0.5", lw=1)
ax["again"].set(title="every printed finding, repeated once", xlabel="original effect", ylabel="replication",
                ylim=(-1.4, 1.6))
ax["again"].legend(loc="upper left")

findings = printed & significant
print(f"real false-alarm rate                 {false_alarm_rate:.1%}")
print(f"power                                 {power:.1%}")
print(f"significant findings that are false   {false_share:.1%}   (formula 1 - PPV: {predicted:.1%})")
print(f"findings that replicate               {replicated[findings].mean():.1%}")
print(f"average effect, original              {np.abs(d[findings]).mean():.2f}")
print(f"average effect, replication           {(again_d * np.sign(d))[findings].mean():.2f}")
plt.show()
