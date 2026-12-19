"""Eval-driven development: a golden set against vibe checks.

Two teams improve the same LLM product with 40 changes that sometimes break other things.
One tests every change on a fixed golden set, the other looks at a handful of examples.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GOLDEN_SET = 200   # items in the eval-driven team's golden set (20-1000)
BREAKS = 0.4       # chance that a change also breaks another category (0-0.8)
VIBE_CHECK = 5     # examples the other team looks at (1-20)
SEED = 2
ITERATIONS = 40
OTHER_RUNS = 200   # extra runs with other random numbers: what is typical?

CATEGORIES = ["format", "refusal", "math", "retrieval", "tone", "hallucination"]
SHARE = np.array([0.20, 0.10, 0.15, 0.25, 0.10, 0.20])           # how often users ask each kind of question
START_FAILURE = np.array([0.30, 0.15, 0.40, 0.35, 0.10, 0.25])   # failure rate of version 0


def pass_rate(failure):
    return 1 - SHARE @ failure


def sample_items(n, rng):
    """An item has a category and a difficulty. It fails when the failure rate of its category is above it."""
    return rng.choice(len(CATEGORIES), n, p=SHARE), rng.random(n)


def count_failures(failure, items):
    """Error analysis: the number of failing items in each category."""
    category, difficulty = items
    return np.bincount(category[difficulty < failure[category]], minlength=len(CATEGORIES))


def propose_change(failure, target, rng):
    """A change removes 20-60% of the target's failures, but may break another category."""
    new = failure.copy()
    new[target] *= 1 - rng.uniform(0.2, 0.6)
    breaks_something = rng.random() < BREAKS
    if breaks_something:
        other = (target + rng.integers(1, len(CATEGORIES))) % len(CATEGORIES)
        new[other] = min(0.95, new[other] + rng.uniform(0.1, 0.4) * (1 - new[other]))
    return new, breaks_something


def eval_driven_step(failure, golden_set, rng):
    """Work on the biggest failure bucket; accept only if nothing on the golden set says the change is worse."""
    before = count_failures(failure, golden_set)
    new, broke = propose_change(failure, np.argmax(before), rng)
    after = count_failures(new, golden_set)
    accept = after.sum() <= before.sum() and np.all(after <= before + 1)
    return (new, 1, broke) if accept else (failure, 0, 0)


def vibe_check_step(failure, rng):
    """Work on the first failure you happen to see; accept if the same few examples do not look worse."""
    examples = sample_items(VIBE_CHECK, rng)
    before = count_failures(failure, examples)
    seen = examples[0][examples[1] < failure[examples[0]]]
    target = seen[0] if len(seen) else rng.integers(len(CATEGORIES))
    new, broke = propose_change(failure, target, rng)
    accept = count_failures(new, examples).sum() <= before.sum()
    return (new, 1, broke) if accept else (failure, 0, 0)


def develop(seed):
    """Both teams work for 40 iterations. Returns failure rates after every iteration and shipping counts."""
    rng = np.random.default_rng(seed)
    golden_set = sample_items(GOLDEN_SET, rng)
    evals, vibes = [START_FAILURE], [START_FAILURE]
    shipped = np.zeros((2, 2), int)                  # rows: teams; columns: shipped, shipped with a regression
    for _ in range(ITERATIONS):
        new, ship, broke = eval_driven_step(evals[-1], golden_set, rng)
        evals.append(new)
        shipped[0] += ship, broke
        new, ship, broke = vibe_check_step(vibes[-1], rng)
        vibes.append(new)
        shipped[1] += ship, broke
    return np.array(evals), np.array(vibes), golden_set, shipped


# --- compute ------------------------------------------------------------
evals, vibes, golden_set, shipped = develop(SEED)
measured = [1 - count_failures(f, golden_set).sum() / GOLDEN_SET for f in evals]
finals = np.array([[pass_rate(run[-1]) for run in develop(1000 + s)[:2]] for s in range(OTHER_RUNS)])
quartiles = np.quantile(finals, [0.25, 0.5, 0.75], axis=0).T

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), layout="constrained")
steps = np.arange(ITERATIONS + 1)
top.plot(steps, measured, "C0--", lw=1.3, label="eval-driven, measured on its golden set")
top.plot(steps, [pass_rate(f) for f in evals], "C0", lw=2.5, label="eval-driven, true pass rate")
top.plot(steps, [pass_rate(f) for f in vibes], "C1", lw=2.5, label="vibe checks, true pass rate")
for (low, mid, high), color in zip(quartiles, ["C0", "C1"]):
    top.errorbar(ITERATIONS + 1.2, mid, [[mid - low], [high - mid]], fmt="o", color=color, capsize=4)
top.set(title=f"one run (points on the right: median and middle half of {OTHER_RUNS} other runs)",
        xlabel="iteration (one proposed change each)", ylabel="pass rate", ylim=(0.5, 1.01))
top.legend(loc="lower right")

x = np.arange(len(CATEGORIES))
bottom.plot(x, START_FAILURE, "k_", ms=40, label="version 0")
bottom.bar(x - 0.18, evals[-1], 0.34, color="C0", label="eval-driven")
bottom.bar(x + 0.18, vibes[-1], 0.34, color="C1", label="vibe checks")
bottom.set_xticks(x, CATEGORIES)
bottom.set(title=f"what still fails after {ITERATIONS} iterations", ylabel="true failure rate in the category")
bottom.legend(markerscale=0.4)

p = pass_rate(evals[-1])
error = np.sqrt(p * (1 - p) / GOLDEN_SET)
print(f"{'':<28}{'eval-driven':>13}{'vibe checks':>13}")
print(f"{'true pass rate, start':<28}{pass_rate(START_FAILURE):>13.1%}{pass_rate(START_FAILURE):>13.1%}")
print(f"{'true pass rate, end':<28}{p:>13.1%}{pass_rate(vibes[-1]):>13.1%}")
print(f"{'changes shipped':<28}{shipped[0, 0]:>13}{shipped[1, 0]:>13}")
print(f"{'shipped with a regression':<28}{shipped[0, 1]:>13}{shipped[1, 1]:>13}")
print(f"{f'median end of {OTHER_RUNS} runs':<28}{quartiles[0, 1]:>13.1%}{quartiles[1, 1]:>13.1%}")
print(f"golden set: standard error {error:.1%}, smallest change it can detect about {2.8 * error:.1%} (unpaired)")
plt.show()
