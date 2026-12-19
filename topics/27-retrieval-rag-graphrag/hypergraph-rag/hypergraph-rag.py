"""Hypergraph and agentic GraphRAG.

Part 1 stores facts with three or more participants as pairs and counts the "phantom" facts that
appear. Part 2 trains a tiny search agent with GRPO to decide between searching again and answering.
"""
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FACTS = 8              # voyages in the logbook
SEARCH_HIT = 0.8       # chance that one search finds the next missing fact
JUDGEMENT = 0.9        # chance that the agent judges correctly whether its evidence is complete
PRICE = 0.06           # cost of every search
LOGBOOKS = 100         # random logbooks per point of the curve
SEED = 1

NAMES = [["Moreno", "Adler", "Tran", "Wolfe", "Ito"], ["Vela", "Kestrel", "Otter", "Falcon", "Comet"],
         ["Saro", "Pellmar", "Thule", "Orvan", "Marrow"]]
M = 5                  # names per role
MAX_SEARCHES, GROUP, QUESTIONS, GRPO_STEPS = 5, 8, 16, 150
rng = np.random.default_rng(SEED)


# --- part 1: what is lost when facts are cut into pairs --------------------
def random_facts(n, roles):
    codes = rng.choice(M**roles, n, replace=False)
    return {tuple(int(c) // M**i % M for i in range(roles)) for c in codes}


def phantom_facts(facts, roles):
    """Combinations that never happened although every pair of their members is linked."""
    linked = {(i, f[i], j, f[j]) for f in facts for i, j in combinations(range(roles), 2)}
    grid = np.ones((M,) * roles, bool)
    for i, j in combinations(range(roles), 2):       # a combination survives if all its pairs are linked
        table = np.zeros((M, M), bool)
        for a, x, b, y in linked:
            if (a, b) == (i, j):
                table[x, y] = True
        shape = [M if r in (i, j) else 1 for r in range(roles)]
        grid &= table.reshape(shape)
    return [c for c in map(tuple, np.argwhere(grid).tolist()) if c not in facts]


def say(fact):
    captain, ship, port = (NAMES[r][v] for r, v in enumerate(fact))
    return f"{captain} sailed the {ship} to {port}"


logbook = random_facts(FACTS, 3)
phantoms = phantom_facts(logbook, 3)
counts = np.array([2, 4, 6, 8, 10, 12, 15, 18, 21, 25])
curves = {roles: [np.mean([len(phantom_facts(random_facts(n, roles), roles)) for _ in range(LOGBOOKS)])
                  for n in counts if n <= M**roles] for roles in (2, 3, 4)}
p = 1 - (1 - (M - 1) / (M**3 - 1)) ** counts          # chance that some other fact links a given pair
formula = (M**3 - counts) * p**3


# --- part 2: search again or answer? ---------------------------------------
sigmoid = lambda z: 1 / (1 + np.exp(-z))
policy = np.zeros((2, MAX_SEARCHES))                  # logit of "search again" [evidence looks complete?, turn]


def episode(needed):
    """One try at a question that needs some facts. Returns the reward and the decisions taken."""
    have, log = 0, []
    for turn in range(MAX_SEARCHES):
        have += rng.random() < SEARCH_HIT
        complete = have >= needed
        looks = int(complete if rng.random() < JUDGEMENT else not complete)
        if turn == MAX_SEARCHES - 1:
            break
        again = rng.random() < sigmoid(policy[looks, turn])
        log.append((looks, turn, again))
        if not again:
            break
    return complete - PRICE * (turn + 1), log


def evaluate(search_again):
    """Exact share of right answers and mean number of searches, by following every branch."""
    right = searches = 0.0
    for needed in (1, 2, 3):
        state = {0: 1.0}                              # facts found so far -> probability of still searching
        for turn in range(MAX_SEARCHES):
            searches += sum(state.values()) / 3
            new = {}
            for have, prob in state.items():
                for gain, q in ((0, 1 - SEARCH_HIT), (1, SEARCH_HIT)):
                    new[have + gain] = new.get(have + gain, 0) + prob * q
            state = {}
            for have, prob in new.items():
                says_complete = JUDGEMENT if have >= needed else 1 - JUDGEMENT
                go_on = 0.0 if turn == MAX_SEARCHES - 1 else (
                    says_complete * search_again[1, turn] + (1 - says_complete) * search_again[0, turn])
                right += (have >= needed) * prob * (1 - go_on) / 3
                state[have] = prob * go_on
    return right, searches


history = [evaluate(sigmoid(policy))]
for _ in range(GRPO_STEPS):
    grad = np.zeros_like(policy)
    for _ in range(QUESTIONS):
        needed = rng.integers(1, 4)
        tries = [episode(needed) for _ in range(GROUP)]
        rewards = np.array([r for r, _ in tries])
        if rewards.std() < 1e-6:
            continue                                  # all tries equally good: nothing to learn
        advantage = (rewards - rewards.mean()) / rewards.std()
        for a, (_, log) in zip(advantage, tries):
            for looks, turn, again in log:            # gradient of the log-probability of the decision
                grad[looks, turn] += a * (again - sigmoid(policy[looks, turn])) / GROUP
    policy = np.clip(policy + 0.25 * grad, -6, 6)
    history.append(evaluate(sigmoid(policy)))
history = np.array(history)
once, always = evaluate(np.zeros((2, MAX_SEARCHES))), evaluate(np.ones((2, MAX_SEARCHES)))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
where = lambda role, v: (role, M - 1 - v)
for fact in logbook:
    for i, j in combinations(range(3), 2):
        ax[0, 0].annotate("", where(j, fact[j]), where(i, fact[i]), arrowprops=dict(
            arrowstyle="-", color="0.7", connectionstyle=f"arc3,rad={-0.12 * (j - i == 2)}"))
for i, j in combinations(range(3), 2) if phantoms else []:
    ax[0, 0].annotate("", where(j, phantoms[0][j]), where(i, phantoms[0][i]), arrowprops=dict(
        arrowstyle="-", color="C7", lw=3, connectionstyle=f"arc3,rad={-0.12 * (j - i == 2)}"))
for role, v in product(range(3), range(M)):
    ax[0, 0].plot(*where(role, v), "o", color="0.35", ms=8)
    ax[0, 0].annotate(NAMES[role][v], where(role, v), xytext=(0, 8), textcoords="offset points", ha="center")
ax[0, 0].set(title=f"{FACTS} facts as pairs; red: a phantom" if phantoms else f"{FACTS} facts as pairs, no phantom",
             xticks=range(3), xticklabels=["captain", "ship", "port"], yticks=[], xlim=(-0.4, 2.4), ylim=(-0.4, 4.6))
ax[0, 0].grid(False)
for roles, color in [(2, "C0"), (3, "C7"), (4, "C6")]:
    ax[0, 1].plot(counts[:len(curves[roles])], curves[roles], "o-", ms=4, color=color, label=f"{roles} participants")
ax[0, 1].plot(counts, formula, "k--", lw=1.2, label="formula, 3 participants")
ax[0, 1].set(title="phantom facts in the pair graph", xlabel="facts stored", ylabel="phantoms")
ax[0, 1].legend()
shown = sigmoid(policy[:, :-1])
ax[1, 0].imshow(shown, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for (i, t), v in np.ndenumerate(shown):
    ax[1, 0].text(t, i, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.5 else "k", fontsize=12)
ax[1, 0].set(title="trained agent: chance of searching again", xlabel="after search number", xticks=range(4),
             xticklabels=range(1, 5), yticks=[0, 1], yticklabels=["looks\nincomplete", "looks\ncomplete"])
ax[1, 0].grid(False)
ax[1, 1].plot(history[:, 0], label="right answers")
ax[1, 1].plot(history[:, 1] / MAX_SEARCHES, label=f"searches used / {MAX_SEARCHES}")
ax[1, 1].axhline(once[0], color="C3", ls="--", label="always 1 search")
ax[1, 1].axhline(always[0], color="C6", ls="--", label=f"always {MAX_SEARCHES} searches")
ax[1, 1].set(title="learning with GRPO", xlabel="GRPO step", ylim=(0, 1.04))
ax[1, 1].legend(loc="center right", bbox_to_anchor=(1, 0.64))

print(f"real facts {len(logbook)}, phantom facts {len(phantoms)}")
for f in phantoms[:3]:
    print("   phantom:", say(f))
print(f"average phantoms with 3 participants: {curves[3][3]:.1f} at 8 facts, {curves[3][-1]:.1f} at 25 facts")
print(f"always 1 search     {once[0]:.0%} right, reward {once[0] - PRICE * once[1]:.2f}")
print(f"always {MAX_SEARCHES} searches   {always[0]:.0%} right, reward {always[0] - PRICE * always[1]:.2f}")
print(f"trained agent       {history[-1, 0]:.0%} right with {history[-1, 1]:.2f} searches, "
      f"reward {history[-1, 0] - PRICE * history[-1, 1]:.2f}")
plt.show()
