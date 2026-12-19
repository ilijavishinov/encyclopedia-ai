"""Agentic RAG & query routing: learn when, where and how often to search.

An agent meets five kinds of questions and three sources. Reinforcement learning
(REINFORCE) teaches it from rewards alone: +1 for a right answer, a small price per search.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SEARCH_COST = 0.10   # price of one search, in units of a right answer
SUCCESS = 0.7        # chance that a search in the right source finds the evidence
MEMORY = 0.15        # accuracy without evidence (general knowledge: 0.9)
UPDATES = 400
BATCH = 100          # questions per update
SEED = 3
ACCURACY, MAX_SEARCHES, STEP_SIZE = 0.95, 8, 12   # accuracy with full evidence, search limit, learning rate

ACTIONS = ["answer", "documents", "web", "database"]
# kind of question: (right source, pieces of evidence needed, accuracy from memory)
KINDS = {"general knowledge": (None, 0, 0.9), "our documents": (1, 1, MEMORY), "today's news": (2, 1, MEMORY),
         "a number in the database": (3, 1, MEMORY), "two documents needed": (1, 2, MEMORY)}
source, needed, memory = (list(column) for column in zip(*KINDS.values()))
situations = [(kind, found) for kind in range(5) for found in range(needed[kind] + 1)]
index = {s: i for i, s in enumerate(situations)}
rng = np.random.default_rng(SEED)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def play(policy):
    """One question from start to answer. Returns the visited (situation, action) pairs and the outcome."""
    kind, found, path = rng.integers(5), 0, []
    while True:
        s = index[kind, found]
        a = 0 if len(path) == MAX_SEARCHES else np.searchsorted(policy[s].cumsum(), rng.random())
        path.append((s, min(a, 3)))
        if a == 0:
            full = needed[kind] > 0 and found == needed[kind]
            return path, rng.random() < (ACCURACY if full else memory[kind])
        if a == source[kind] and found < needed[kind] and rng.random() < SUCCESS:
            found += 1


# --- train ----------------------------------------------------------------
theta = np.zeros((len(situations), 4))      # preference for every action in every situation
usual = np.zeros(len(situations))           # baseline: what is normally earned from here on
log = []                                    # (reward, searches, right) per update
for _ in range(UPDATES):
    policy = softmax(theta)
    gradient, earned = np.zeros_like(theta), [[] for _ in situations]
    games = [play(policy) for _ in range(BATCH)]
    for path, right in games:
        searches = len(path) - 1
        for t, (s, a) in enumerate(path):
            reward = right - SEARCH_COST * (searches - t)          # what came after this decision
            gradient[s] += (reward - usual[s]) * (np.eye(4)[a] - policy[s])
            earned[s].append(reward)
    for s, rewards in enumerate(earned):
        if rewards:
            usual[s] += 0.2 * (np.mean(rewards) - usual[s])
    theta += STEP_SIZE * gradient / BATCH
    n, ok = np.mean([len(p) - 1 for p, _ in games]), np.mean([r for _, r in games])
    log.append((ok - SEARCH_COST * n, n, ok))
log, policy = np.array(log), softmax(theta)


# --- the best possible decisions, for comparison ----------------------------
def worth_searching(kind, found):
    missing = needed[kind] - found
    return missing > 0 and ACCURACY - missing * SEARCH_COST / SUCCESS > memory[kind]


best_action = [source[k] if worth_searching(k, e) else 0 for k, e in situations]
with_search = [ACCURACY - n * SEARCH_COST / SUCCESS if n else 0 for n in needed]
best = np.mean(np.maximum(memory, with_search))
# plain RAG: always one document search
hit = [SUCCESS if source[k] == 1 and needed[k] == 1 else 0 for k in range(5)]
plain_right = np.mean([h * ACCURACY + (1 - h) * m for h, m in zip(hit, memory)])

# --- draw ---------------------------------------------------------------
fig, (ax, low) = plt.subplots(2, 1, figsize=(8.5, 8), height_ratios=[1.5, 1], layout="constrained")
ax.imshow(policy, vmin=0, vmax=1, aspect="auto")
for (s, a), p in np.ndenumerate(policy):
    ax.text(a, s, f"{p:.0%}", ha="center", va="center", color="white" if p > 0.5 else "k")
for s, a in enumerate(best_action):
    ax.add_patch(plt.Rectangle((a - 0.47, s - 0.45), 0.94, 0.9, fill=False, edgecolor="C1", lw=2.5))
kinds = list(KINDS)
labels = [kinds[k] if e == 0 else "evidence complete" if e == needed[k] else "1 of 2 found"
          for k, e in situations]
ax.set(title="learned decisions (frame: best possible)", xticks=range(4), xticklabels=ACTIONS,
       yticks=range(len(labels)), yticklabels=labels)
ax.grid(False)
smooth = np.convolve(log[:, 0], np.ones(20) / 20, "valid")
low.plot(np.arange(len(smooth)) + 20, smooth, lw=2.5, label="learning agent")
low.axhline(best, color="C2", ls="--", label="best possible")
low.axhline(plain_right - SEARCH_COST, color="C3", ls="--", label="always one document search")
low.axhline(np.mean(memory), color="0.6", ls=":", label="never search")
low.set(xlabel="training updates", ylabel="reward per question", ylim=(None, 1))
low.legend(ncols=2, loc="lower right")

reward, searches, right = log[-50:].mean(0)
print(f"learned agent   right {right:.0%}, {searches:.2f} searches, reward {reward:.2f}")
print(f"best possible   reward {best:.2f}")
print(f"plain RAG       right {plain_right:.0%}, 1.00 searches, reward {plain_right - SEARCH_COST:.2f}")
print(f"search pays if the price is below {SUCCESS * (ACCURACY - MEMORY):.2f} (one fact), "
      f"{SUCCESS * (ACCURACY - MEMORY) / 2:.2f} (two facts)")
plt.show()
