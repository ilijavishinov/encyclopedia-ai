"""Self-consistency and tree of thoughts.

Part 1: sample several chains of thought and let them vote, or stop as soon as the vote is clear.
Part 2: the Game of 24. Propose moves, judge the half-finished states, keep the best few.
"""
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betainc

# --- knobs (same as on the page) ---------------------------------------
SLIP = 0.2           # chance of a mistake in each of the 4 steps of a chain
SAME_MISTAKE = 0.3   # share of slips that lead to one popular wrong answer
PUZZLE = (4, 9, 10, 13)
KEEP = 3             # states kept per level (b)
PROPOSALS = 8        # moves proposed per state (k)
JUDGE_NOISE = 0.5    # 0 = the judge sees the truth
SEED = 3

STEPS, WRONG_ANSWERS, MOST_CHAINS, QUESTIONS = 4, 8, 40, 1000
PREFERENCE = 3       # the simulated model picks a good move three times as often as a bad one
rng = np.random.default_rng(SEED)


# --- part 1: self-consistency -------------------------------------------
def vote():
    """Accuracy of a vote over 1..40 chains, of one chain, and of stopping early (with its cost)."""
    slip = np.minimum(0.95, SLIP * np.exp(rng.normal(0, 0.6, QUESTIONS)))   # questions differ
    a, b = max(3 * SAME_MISTAKE, 1e-9), max(3 * (1 - SAME_MISTAKE), 1e-9)
    popular = rng.beta(a, b, QUESTIONS) if 0 < SAME_MISTAKE < 1 else np.full(QUESTIONS, float(SAME_MISTAKE))
    right = (1 - slip) ** STEPS
    accuracy, early = np.zeros(MOST_CHAINS), []
    for q in range(QUESTIONS):
        other = (1 - right[q]) * (1 - popular[q]) / WRONG_ANSWERS
        p = np.array([right[q], (1 - right[q]) * popular[q]] + [other] * WRONG_ANSWERS)
        votes, leader, stopped = np.zeros(len(p), int), 0, False
        for i, answer in enumerate(rng.choice(len(p), MOST_CHAINS, p=p / p.sum())):
            votes[answer] += 1
            if votes[answer] > votes[leader]:
                leader = answer
            accuracy[i] += (leader == 0) / QUESTIONS
            second = np.delete(votes, leader).max()
            sure = 1 - betainc(votes[leader] + 1, second + 1, 0.5)   # P(the leader is really ahead)
            if not stopped and (sure >= 0.95 or i == MOST_CHAINS - 1):
                stopped = True
                early.append((i + 1, leader == 0))
    return accuracy, right.mean(), np.mean(early, axis=0)


# --- part 2: the Game of 24 ---------------------------------------------
@cache
def moves(state):
    """All states one move away: take two numbers, combine them, put the result back."""
    out = {}
    for i, a in enumerate(state):
        for j, b in enumerate(state):
            if i == j:
                continue
            rest = [x for n, x in enumerate(state) if n not in (i, j)]
            results = {"+": a + b, "×": a * b} if i < j else {}
            if a >= b:
                results["−"] = a - b
            if b:
                results["÷"] = a / b
            for r in results.values():
                out[tuple(sorted(round(x, 6) for x in rest + [r]))] = None
    return list(out)


@cache
def reachable(state):
    return abs(state[0] - 24) < 1e-4 if len(state) == 1 else any(map(reachable, moves(state)))


@cache
def preferences(state):
    w = np.array([PREFERENCE if reachable(s) else 1 for s in moves(state)], float)
    return w / w.sum()


@cache
def one_chain(state):
    """Exact success rate of a single chain that picks every move by preference."""
    if len(state) == 1:
        return float(reachable(state))
    return sum(p * one_chain(s) for p, s in zip(preferences(state), moves(state)))


def tree_search(start, keep):
    """Returns solved?, thoughts written or judged, and every level as (candidates, kept)."""
    kept, cost, levels = [start], 0, []
    for level in range(3):
        candidates = []
        for parent, state in enumerate(kept):
            p = preferences(state)
            picks = rng.choice(len(p), min(PROPOSALS, len(p)), replace=False, p=p)
            candidates += [(moves(state)[i], parent) for i in picks]
        noise = JUDGE_NOISE if level < 2 else 0     # the final result is checked by arithmetic
        value = [reachable(s) + noise * rng.normal() for s, _ in candidates]
        best = np.argsort(value)[::-1][:keep]
        cost += 2 * len(candidates)
        levels.append((candidates, best))
        kept = [candidates[i][0] for i in best]
    return any(map(reachable, kept)), cost, levels


# --- compute ------------------------------------------------------------
accuracy, single, (early_cost, early_accuracy) = vote()
puzzles = []
while len(puzzles) < 60:
    p = tuple(sorted(rng.integers(1, 14, 4).tolist()))
    if reachable(p):
        puzzles.append(p)
breadths = np.arange(1, 9)
tree = np.array([np.mean([tree_search(p, b)[:2] for p in puzzles * 3], axis=0) for b in breadths])
chain = np.array([one_chain(p) for p in puzzles])
effort = np.geomspace(3, 500, 60)
many = np.array([np.mean(1 - (1 - chain) ** (e / 3)) for e in effort])
solved, _, levels = tree_search(tuple(sorted(PUZZLE)), KEEP)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tree", "tree"], ["vote", "effort"]], figsize=(9, 7.5), layout="constrained")
xs = np.arange(1, MOST_CHAINS + 1)
ax["vote"].plot(xs, accuracy, color="C0", label="vote over N chains")
ax["vote"].axhline(single, color="0.6", ls="--", label="one chain")
ax["vote"].plot(early_cost, early_accuracy, "o", color="C6", ms=9, label="stop when the vote is clear")
ax["vote"].set(title="self-consistency", xlabel="chains per question", ylabel="right answers",
               ylim=(0, 1.03))
ax["vote"].legend(loc="lower right")
ax["effort"].semilogx(tree[:, 1], tree[:, 0], "o-", color="C0", label="tree, keeping 1 … 8 states")
ax["effort"].semilogx(effort, many, color="C1", label="independent chains, each checked")
ax["effort"].set(title="Game of 24: 60 puzzles", xlabel="thoughts per puzzle", ylabel="solved",
                 ylim=(0, 1.03))
ax["effort"].legend(loc="lower right")

a = ax["tree"]
text = dict(ha="left", va="center", fontsize=9)
a.text(-0.42, 0.5, "  ".join(map(str, PUZZLE)), **text)
parent_y = np.array([0.5])
for t, (candidates, best) in enumerate(levels):
    y = np.linspace(0, 1, len(candidates)) if len(candidates) > 1 else np.array([0.5])
    kept_y = 0.5 + (np.arange(len(best)) - (len(best) - 1) / 2) * min(0.2, 1 / len(best))
    for (state, parent), yi in zip(candidates, y):
        a.plot([t, t + 0.4], [parent_y[parent], yi], color="0.6", lw=0.5)
        a.plot(t + 0.4, yi, "o", ms=4, color="C2" if reachable(state) else "0.4", zorder=3)
    for i, yk in zip(best, kept_y):
        state = candidates[i][0]
        a.plot([t + 0.4, t + 0.6], [y[i], yk], color="C0", lw=1.6)
        color = "C2" if reachable(state) else "0.4"
        a.text(t + 0.62, yk, "  ".join(f"{x:.3g}" for x in state), color=color, **text)
    parent_y = kept_y
a.set(title="one tree search (green: 24 is still reachable, blue line: kept by the judge)", xlim=(-0.45, 3))
a.axis("off")

print(f"one chain               {single:.1%}")
print(f"vote over 12 / 40       {accuracy[11]:.1%} / {accuracy[39]:.1%}")
print(f"stop early              {early_accuracy:.1%} with {early_cost:.1f} chains on average")
print(f"Game of 24, one chain   {chain.mean():.1%}")
same_effort = np.mean(1 - (1 - chain) ** (tree[KEEP - 1, 1] / 3))
print(f"tree keeping {KEEP} states   {tree[KEEP - 1, 0]:.1%} with {tree[KEEP - 1, 1]:.0f} thoughts")
print(f"chains, same effort     {same_effort:.1%}")
print(f"{PUZZLE}: {'solved' if solved else 'not solved'} in the search that is drawn")
plt.show()
