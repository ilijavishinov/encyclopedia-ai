"""Hybrid vector + graph RAG.

Simulates three retrievers (keyword, vector, graph) that are good at different types of
questions, and compares fusing their rankings with sending each question to one of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAFFIC = [3, 4, 3]    # relative number of exact-name, paraphrased and multi-hop questions
COVERAGE = 0.85        # share of the facts that made it into the graph
FUSION = "rrf"         # rrf (by rank) or sum (by rescaled score)
K = 5                  # passages that go into the prompt
ROUTER = 0.8           # how often the router recognises the type of question
WEIGHTS = [1/3, 1/3, 1/3]  # your mix: keyword, vector, graph
SEED = 12

RETRIEVERS = ["keyword", "vector", "graph"]
TYPES = ["exact names & codes", "paraphrased", "multi-hop"]
LIFT = np.array([[4.2, 1.6, 1.6],     # head start of the right passage, in standard deviations of the noise:
                 [0.8, 3.8, 1.4],     # one row per type of question, one column per retriever
                 [1.0, 1.6, 4.2]])
PASSAGES, QUESTIONS = 300, 80
rng = np.random.default_rng(SEED)
share = np.array(TRAFFIC) / sum(TRAFFIC)

# --- raw scores: [type, question, retriever, passage]; passage 0 is the right one ---
scores = rng.normal(size=(3, QUESTIONS, 3, PASSAGES))
head_start = np.repeat(LIFT[:, None, :], QUESTIONS, axis=1)
head_start[:, :, 2] *= rng.random((3, QUESTIONS)) < COVERAGE      # fact missing: the graph has no clue
scores[..., 0] += head_start

if FUSION == "rrf":
    rank = (-scores).argsort(-1).argsort(-1) + 1
    votes = 1 / (60 + rank)
else:
    low, high = scores.min(-1, keepdims=True), scores.max(-1, keepdims=True)
    votes = (scores - low) / (high - low)


def recall(weights):
    """Share of questions, per type, whose right passage is in the top K of the weighted vote."""
    total = np.einsum("r,tqrp->tqp", np.asarray(weights, float), votes)
    rank = 1 + (total[..., 1:] > total[..., :1]).sum(-1)
    return (rank <= K).mean(1)


n = 14
mixes = np.array([(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)]) / n
value = np.array([recall(w) @ share for w in mixes])
best = mixes[value.argmax()]

alone = np.array([recall(w) for w in np.eye(3)])                  # [retriever, type]
right = np.diag(alone)                                            # each type handled by its specialist
wrong = (alone.sum(0) - right) / 2                                # or by one of the other two
router = ROUTER * right + (1 - ROUTER) * wrong
equal = recall([1/3, 1/3, 1/3])
needed = (equal @ share - wrong @ share) / (right @ share - wrong @ share)

# --- draw ---------------------------------------------------------------
fig, (left, mid) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", width_ratios=[1, 1.35])
corner = lambda w: (np.asarray(w)[..., 1] + np.asarray(w)[..., 2] / 2, np.asarray(w)[..., 2] * np.sqrt(3) / 2)
heat = left.tripcolor(*corner(mixes), value, shading="gouraud", cmap="Blues")
left.plot(*corner(best), "*", color="C1", ms=18, mec="white", label="best mix")
left.plot(*corner(WEIGHTS), "o", color="C1", ms=9, mec="k", label="your mix")
for name, (x, y), va in zip(RETRIEVERS, [(0, -0.03), (1, -0.03), (0.5, 0.89)], ["top", "top", "bottom"]):
    left.text(x, y, name + " only", ha="center", va=va)
left.set(title=f"right passage in the top {K}, for every mix", aspect="equal", xlim=(-0.2, 1.2), ylim=(-0.12, 1))
left.axis("off")
left.legend(loc="upper left")
fig.colorbar(heat, ax=left, shrink=0.7, format=lambda v, _: f"{v:.0%}")

rows = {**dict(zip(RETRIEVERS, alone)), "equal mix": equal, "best mix": recall(best), f"router\n({ROUTER:.0%} right)": router}
x = np.arange(len(rows))
for t, color in enumerate(["C3", "C2", "C6"]):
    mid.bar(x + (t - 1) * 0.25, [r[t] for r in rows.values()], 0.23, color=color, label=TYPES[t])
for i, r in enumerate(rows.values()):
    mid.hlines(r @ share, i - 0.4, i + 0.4, color="k", lw=2.5)
    mid.text(i, 1.03, f"{r @ share:.0%}", ha="center", weight="bold")
mid.set(title="by type of question (line and number: average over the traffic)\n", xticks=x, xticklabels=rows, ylim=(0, 1.1),
        ylabel=f"recall@{K}")
mid.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)

for name, r in zip(RETRIEVERS, alone):
    print(f"{name + ' only':<14}{r @ share:.0%}")
print(f"{'equal mix':<14}{equal @ share:.0%}")
print(f"{'best mix':<14}{value.max():.0%} at keyword {best[0]:.0%}, vector {best[1]:.0%}, graph {best[2]:.0%}")
print(f"{'router':<14}{router @ share:.0%}; it beats the equal mix if it is right more than {needed:.0%} of the time")
plt.show()
