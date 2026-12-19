"""Difference-in-differences.

Design "one date": the classic two-group estimate and its event-study plot.
Design "staggered": groups start at different dates; the usual regression is
split into its simple comparisons, including the forbidden ones.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DESIGN = "one date"    # "one date" or "staggered"
EFFECT = 1.5           # effect when treatment starts
GROWTH = 0.0           # extra effect per period after that
TREND = 0.0            # drift of the treated groups that has nothing to do with the treatment
NOISE = 1.0
NEVER_TREATED = True   # keep a never-treated group (staggered design only)
UNITS = 40             # units per group
SEED = 30

TIME = np.arange(-5, 7)
if DESIGN == "one date":
    GROUPS = {"treated": (0, 6, 1), "comparison": (np.inf, 3, 0)}   # name: (start, level, share of TREND)
else:
    GROUPS = {"early adopters": (-2, 7, 1.5), "late adopters": (3, 4.5, 1)}
    if NEVER_TREATED:
        GROUPS["never treated"] = (np.inf, 2, 0)


def untreated_outcome(level, drift):
    common_shock = 0.22 * TIME + 0.6 * np.sin(0.9 * TIME)
    return level + common_shock + drift * TREND * (TIME + 5)


def effect(start):
    return np.where(TIME >= start, EFFECT + GROWTH * np.maximum(TIME - min(start, 99), 0), 0.0)


# --- simulate: one array (units × periods) per group --------------------
rng = np.random.default_rng(SEED)
names, starts = list(GROUPS), [g[0] for g in GROUPS.values()]
panel = []
for start, level, drift in GROUPS.values():
    unit_level = rng.normal(0, 1.5, (UNITS, 1))
    noise = rng.normal(0, NOISE, (UNITS, len(TIME)))
    panel.append(untreated_outcome(level, drift) + effect(start) + unit_level + noise)
mean = np.array([p.mean(0) for p in panel])          # groups × periods


def did(a, b, after, before):
    """Change of group a minus change of group b."""
    return (mean[a, after].mean() - mean[a, before].mean()) - (mean[b, after].mean() - mean[b, before].mean())


def difference_of_means(a, b):
    """Two-sample difference and standard error; a and b hold one number per unit."""
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def twfe():
    """Regression on group and period dummies: demean the treatment both ways, then regress."""
    D = np.array([TIME >= s for s in starts], float)
    D_tilde = D - D.mean(1, keepdims=True) - D.mean(0) + D.mean()
    return (D_tilde * mean).sum() / (D_tilde**2).sum(), (D_tilde**2).mean(), D.mean(1)


def goodman_bacon(V, share_treated):
    """All 2×2 comparisons hidden in the regression, with their weights."""
    s, (early, late) = 1 / len(names), share_treated[:2]   # s: share of each group in the sample
    middle = (TIME >= starts[0]) & (TIME < starts[1])      # early is treated, late not yet
    parts = []
    if NEVER_TREATED:
        for k, name in enumerate(["early vs never", "late vs never"]):
            on, share = TIME >= starts[k], share_treated[k]
            parts.append((name, s**2 * share * (1 - share) / V, did(k, 2, on, ~on), "C2"))
    w = s**2 * (early - late) * (1 - early) / V
    parts.append(("early vs not-yet-treated late", w, did(0, 1, middle, TIME < starts[0]), "C2"))
    w = s**2 * late * (early - late) / V
    parts.append(("late vs already-treated early", w, did(1, 0, TIME >= starts[1], middle), "C7"))
    return parts


# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.4), height_ratios=[1.4, 1], layout="constrained")
colors = ["C1", "C0"] if DESIGN == "one date" else ["C1", "C6", "C0"]
for k, (name, (start, level, drift)) in enumerate(GROUPS.items()):
    top.plot(TIME, mean[k], "o-", color=colors[k], label=name)
    if start < np.inf:
        parallel = mean[1] + (mean[0] - mean[1])[TIME < 0].mean()   # comparison group, shifted up
        without = parallel if DESIGN == "one date" else untreated_outcome(level, drift)
        top.plot(TIME, without, "--", color=colors[k], label=f"{name}, without treatment")
        top.fill_between(TIME, without, mean[k], where=TIME >= start - 1, color=colors[k], alpha=0.15)
        top.axvline(start - 0.5, color=colors[k], ls=":")
top.set(xlabel="period", ylabel="average outcome")
top.legend(fontsize=8)

on = TIME >= 0
if DESIGN == "one date":
    estimate, se = difference_of_means(*(p[:, on].mean(1) - p[:, ~on].mean(1) for p in panel))
    base = np.flatnonzero(TIME == -1)[0]
    since_base = [p - p[:, [base]] for p in panel]
    gaps = np.array([difference_of_means(a, b) for a, b in zip(since_base[0].T, since_base[1].T)])
    bottom.errorbar(TIME, gaps[:, 0], 1.96 * gaps[:, 1], fmt="o", color="C2",
                    label="gap vs period −1, 95% CI")
    bottom.plot(TIME, effect(0), "k:", label="true effect")
    bottom.axhline(0, color="0.6", lw=1)
    bottom.set(title="event study", xlabel="period relative to the policy", ylabel="gap")
    print(f"true average effect      {effect(0)[on].mean():.2f}")
    print(f"DiD estimate             {estimate:.2f} ± {1.96 * se:.2f}")
    print(f"before/after only        {mean[0, on].mean() - mean[0, ~on].mean():.2f}")
    print(f"after only, two groups   {mean[0, on].mean() - mean[1, on].mean():.2f}")
else:
    beta, V, share_treated = twfe()
    parts = goodman_bacon(V, share_treated)
    att = np.concatenate([effect(s)[TIME >= s] for s in starts if s < np.inf]).mean()
    for name, w, value, color in parts:
        bottom.scatter(w, value, s=60, color=color, zorder=3)
        bottom.annotate(name, (w, value), xytext=(8, 5), textcoords="offset points", fontsize=8.5)
    bottom.axhline(beta, color="C7", label=f"regression (TWFE): {beta:.2f}")
    bottom.axhline(att, color="k", ls="--", label=f"true average effect: {att:.2f}")
    bottom.set(title="the comparisons inside the regression (red: forbidden)", xlabel="weight",
               ylabel="2×2 estimate", xlim=(0, 0.8))
    clean = []   # every group and period, against groups that are not treated yet
    for k, start in enumerate(starts):
        for j in np.flatnonzero(TIME >= start):
            controls = [c for c, s in enumerate(starts) if s > TIME[j]]
            before = np.flatnonzero(TIME == start - 1)[0]
            if controls:
                change = mean[:, j] - mean[:, before]
                clean.append(change[k] - change[controls].mean())
    print(f"true average effect      {att:.2f}")
    print(f"TWFE regression          {beta:.2f}")
    print(f"clean comparisons only   {np.mean(clean):.2f}")
    for name, w, value, _ in parts:
        print(f"  {name:<31} weight {w:.2f}, estimate {value:.2f}")
    weighted_sum = sum(w * value for _, w, value, _ in parts)
    print(f"  weights sum to {sum(p[1] for p in parts):.2f}, weighted sum {weighted_sum:.2f}")
bottom.legend(loc="upper left" if DESIGN == "one date" else "upper right")
plt.show()
