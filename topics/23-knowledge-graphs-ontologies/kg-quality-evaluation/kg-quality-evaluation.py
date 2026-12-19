"""Knowledge graph quality and evaluation.

Part 1 scores four simulated link predictors under different test rules (filter, ties, samples).
Part 2 measures completeness, consistency and accuracy of a small simulated graph.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FILTERED = True                      # remove other right answers that the graph knows
TIES = "realistic"                   # realistic, optimistic, pessimistic
CANDIDATES = 1000                    # compare the hidden answer with this many (10 to 1000)
UNKNOWN = 0.0                        # share of the other right answers that the graph does not know
METRIC = "MRR"                       # MRR or Hits@10
MISSING = 0.25                       # part 2: share of facts that are missing
WRONG = 0.12                         # share of facts that are wrong
AUDIT = 60                           # facts checked by hand
SEED = 0

rng = np.random.default_rng(SEED)

# --- part 1: one hidden fact per row, its true answer is column 0 ----------
TESTS, POOL = 300, 1000
others = 1 + rng.exponential(1 / 0.18, TESTS).astype(int)              # other right answers per question
right = np.zeros((TESTS, POOL), bool)
for row, k in enumerate(others):
    right[row, 1 + rng.permutation(POOL - 1)[:k]] = True
right[:, 0] = True
# decides which right answers are unknown
unknown_order = rng.random((TESTS, POOL))
noise = rng.normal(size=(TESTS, POOL))
models = {
    "good": noise + 3.3 * right,
    "weak": noise + 2.0 * right,
    "weak, capped": np.minimum(noise + 2.0 * right, 1.0),
    "same score": np.full((TESTS, POOL), 7.0),
}
SHARE_OF_TIES = {"optimistic": 0.0, "realistic": 0.5, "pessimistic": 1.0}


def evaluate(score, filtered=FILTERED, ties=TIES, candidates=CANDIDATES, unknown=UNKNOWN, see_all=False):
    """Rank of the hidden answer, then MRR or Hits@10. see_all: the filter knows the whole truth."""
    known = right & (unknown_order >= unknown)
    skip = right if see_all else known & filtered
    rivals = ~skip
    rivals[:, 0] = False
    rivals[:, candidates:] = False
    above = ((score > score[:, :1]) & rivals).sum(1)
    equal = ((score == score[:, :1]) & rivals).sum(1)
    rank = 1 + above + SHARE_OF_TIES[ties] * equal
    return np.mean(1 / rank) if METRIC == "MRR" else np.mean(rank <= 10)


# --- part 2: 80 people with six facts each -----------------------------------
PEOPLE, FACTS = 80, ["born", "died", "birthplace", "mother", "spouse", "job"]


def make_graph(rng):
    """Stored values and the state of every fact: 1 right, 0 wrong, -1 missing, nan no such fact."""
    born = rng.integers(1700, 1900, PEOPLE)
    truth = np.zeros((PEOPLE, 6), int)
    truth[:, 0], truth[:, 1] = born, born + rng.integers(25, 90, PEOPLE)
    truth[:, 2], truth[:, 5] = rng.integers(0, 20, PEOPLE), rng.integers(0, 12, PEOPLE)
    age = born[:, None] - born[None]
    possible = (age >= 18) & (age <= 42)
    truth[:, 3] = [rng.choice(np.flatnonzero(p)) if p.any() else -1 for p in possible]
    order = np.argsort(born)
    truth[order[::2], 4], truth[order[1::2], 4] = order[1::2], order[::2]

    lie = np.column_stack([rng.integers(1700, 1960, (PEOPLE, 2)),
                           (truth[:, 2] + rng.integers(1, 20, PEOPLE)) % 20,
                           rng.integers(0, PEOPLE, (PEOPLE, 2)),
                           (truth[:, 5] + rng.integers(1, 12, PEOPLE)) % 12])
    lie[rng.random(PEOPLE) < 0.25, 2] = 999                            # a person stored as a birthplace
    stored = np.where(rng.random((PEOPLE, 6)) < WRONG, lie, truth)
    fame = (np.arange(PEOPLE) + 0.5) / PEOPLE                          # 0 famous, 1 unknown
    missing = rng.random((PEOPLE, 6)) < np.minimum(0.97, 2 * MISSING * fame)[:, None]
    state = np.where(missing, -1.0, stored == truth)
    state[truth[:, 3] < 0, 3] = np.nan
    return stored, state


def broken_rules(stored, state):
    """Each violation is a list of the facts involved. The rules never look at the truth."""
    has = state >= 0
    out = []
    for i, (born, died, place, mother, spouse, _) in enumerate(stored):
        if has[i, 0] and has[i, 1] and not 0 <= died - born <= 110:
            out.append([(i, 0), (i, 1)])
        if has[i, 2] and place == 999:
            out.append([(i, 2)])
        if has[i, 3] and has[i, 0] and has[mother, 0] and not 12 <= born - stored[mother, 0] <= 60:
            out.append([(i, 3), (i, 0), (mother, 0)])
        if has[i, 4] and has[spouse, 4] and stored[spouse, 4] != i:
            out.append([(i, 4), (spouse, 4)])
    return out


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half


# --- compute ------------------------------------------------------------
fair_rules = dict(ties="realistic", candidates=POOL, see_all=True)
table = {name: (evaluate(s), evaluate(s, **fair_rules)) for name, s in models.items()}
sizes = [10, 20, 50, 100, 200, 500, 1000]
stored, state = make_graph(rng)
violations = broken_rules(stored, state)
flagged = np.zeros_like(state, bool)
for facts in violations:
    for i, k in facts:
        flagged[i, k] = True
exists, present, wrong = ~np.isnan(state), state >= 0, state == 0
checked = rng.permutation(np.argwhere(present))[:AUDIT]
n_right = int(sum(state[i, k] for i, k in checked))
low, high = wilson(n_right, len(checked))

# --- draw ---------------------------------------------------------------
fig, panels = plt.subplot_mosaic([["bars", "curve"], ["graph", "graph"]], figsize=(11, 7),
                                 layout="constrained")
ax = [panels["bars"], panels["curve"], panels["graph"]]
for k, (name, (reported, fair)) in enumerate(table.items()):
    ax[0].bar(k, reported, 0.6, color=f"C{k}")
    ax[0].plot([k - 0.36, k + 0.36], [fair, fair], color="k", lw=3, label="fair score" if k == 0 else None)
    curve = [evaluate(models[name], candidates=m) for m in sizes]
    ax[1].semilogx(sizes, curve, "o-", color=f"C{k}", label=name)
ax[0].set_xticks(range(len(table)), table, fontsize=8)
ax[0].set(title=f"reported: {'filtered' if FILTERED else 'raw'}, {TIES} ties, {CANDIDATES} candidates",
          ylabel=METRIC,
          ylim=(0, 1.05))
ax[0].legend(fontsize=8)
ax[1].set(title="fewer candidates, better scores", xlabel="candidates compared", ylabel=METRIC,
          ylim=(0, 1.05))
ax[1].legend(fontsize=8)
picture = np.ones((6, PEOPLE, 3))
for value, color in ((1, "C2"), (0, "C7"), (-1, "0.9")):
    picture[(state == value).T] = plt.matplotlib.colors.to_rgb(color)
ax[2].imshow(picture, aspect="auto", interpolation="nearest")
ax[2].plot(*np.argwhere(flagged).T, "k", ls="", marker="x", ms=5, label="breaks a rule")
ax[2].plot(checked[:, 0], checked[:, 1], "ks", mfc="none", ms=9, label="checked by hand")
ax[2].set_yticks(range(6), FACTS)
ax[2].set_xticks(np.arange(PEOPLE + 1) - 0.5, minor=True)
ax[2].set(title="the graph: green right, red wrong, grey missing", xlabel="people, famous to unknown")
ax[2].grid(False)
ax[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)

print(f"{METRIC:<22}reported   fair")
for name, (reported, fair) in table.items():
    print(f"  {name:<20}{reported:8.2f}{fair:7.2f}")
cover = [present[part].sum() / exists[part].sum() for part in (slice(None), slice(20), slice(60, None))]
print(f"completeness          {cover[0]:.0%}, 20 most famous {cover[1]:.0%}, 20 least known {cover[2]:.0%}")
caught = (flagged & wrong).sum()
print(f"consistency           {len(violations)} broken rules touch {caught / max(1, wrong.sum()):.0%} "
      f"of the wrong facts; "
      f"{caught / max(1, flagged.sum()):.0%} of the flagged facts are wrong")
print(f"accuracy              {1 - wrong.sum() / present.sum():.0%}, "
      f"estimated from {len(checked)} checks: {low:.0%} to {high:.0%}")
plt.show()
