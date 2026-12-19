"""Rerankers & cross-encoders: how many candidates should be reranked?

Simulates a fast first stage and a better but occasionally fooled reranker, and
measures nDCG@10 against the number of candidates passed from one to the other.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CANDIDATES = 100            # n: how many first-stage results are reranked
FIRST_QUALITY = 3.0         # distance between relevant and irrelevant scores, in noise units
RERANKER_QUALITY = 4.5
MISTAKES = 0.5              # % of irrelevant passages the reranker wrongly finds convincing
ADD_FIRST_SCORE = False     # sort by the sum of both scores instead of the reranker's alone
QUESTION = 0                # which question to draw
SEED = 14

PASSAGES, RELEVANT, QUESTIONS = 2000, 5, 120
DEPTHS = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]

# --- simulate both stages: passages 0-4 are the relevant ones -------------
rng = np.random.default_rng(SEED)
relevant = np.arange(PASSAGES) < RELEVANT
first = FIRST_QUALITY * relevant + rng.normal(size=(QUESTIONS, PASSAGES))
fooled = ~relevant & (rng.random((QUESTIONS, PASSAGES)) < MISTAKES / 100)
rerank = RERANKER_QUALITY * (relevant | fooled) + rng.normal(size=(QUESTIONS, PASSAGES))
final = rerank + first if ADD_FIRST_SCORE else rerank

discount = 1 / np.log2(np.arange(10) + 2)               # value of places 1 to 10
first_order = np.argsort(-first, axis=1)


def ndcg10(orders):
    """Average nDCG@10: discounted relevant places, divided by the perfect order."""
    top = relevant[orders[:, :10]]
    return (top @ discount).mean() / discount[:RELEVANT].sum()


def reranked(n, scores):
    """Take the first n candidates of the first stage and sort them by the given scores."""
    candidates = first_order[:, :n]
    order = np.argsort(-np.take_along_axis(scores, candidates, 1), axis=1)
    return np.take_along_axis(candidates, order, 1)


# --- compute ------------------------------------------------------------
perfect = np.broadcast_to(relevant.astype(float), first.shape)
ours = [ndcg10(reranked(n, final)) for n in DEPTHS]
ceiling = [ndcg10(reranked(n, perfect)) for n in DEPTHS]    # relevant candidates first: the best possible
alone = ndcg10(first_order)
mine, limit = ndcg10(reranked(CANDIDATES, final)), ndcg10(reranked(CANDIDATES, perfect))

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.8), width_ratios=[1, 1.3], layout="constrained")
before, after = first_order[QUESTION, :CANDIDATES], reranked(CANDIDATES, final)[QUESTION]
place_after = {p: r + 1 for r, p in enumerate(after)}
left.axhspan(0.9, 10.5, color="C2", alpha=0.12)
for r, p in enumerate(before, 1):
    color = "C1" if relevant[p] else "C7" if fooled[QUESTION, p] else "0.6"
    strong = color != "0.6"
    left.plot([0, 1], [r, place_after[p]], "o-", color=color, lw=2.2 if strong else 0.5, ms=5 if strong else 1.5,
              alpha=1 if strong else 0.45, zorder=3 if strong else 1)
for color, name in [("C1", "relevant"), ("C7", "irrelevant, reranker fooled"), ("0.6", "others")]:
    left.plot([], [], "o-", color=color, label=name)
left.set_yscale("log")
left.set(ylim=(CANDIDATES * 1.1, 0.9), xlim=(-0.15, 1.15), xticks=[0, 1], xticklabels=["first stage", "reranked"],
         ylabel="place in the list (green: top 10)", title=f"question {QUESTION + 1}, {CANDIDATES} candidates")
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=3, fontsize=7.5)
right.axhline(alone, color="C0", lw=2, label="first stage alone")
right.plot(DEPTHS, ours, "o-", color="C1", label="with reranker")
right.plot(DEPTHS, ceiling, ":", color="0.4", lw=2, label="perfect reranker (ceiling)")
right.plot(CANDIDATES, mine, "ko", mfc="none", ms=12, label=f"n = {CANDIDATES}")
right.set_xscale("log")
right.set(xlabel="candidates reranked n", ylabel="nDCG@10", ylim=(0, 1.04))
right.legend(loc="lower left")

best = int(np.argmax(ours))
print(f"first stage alone       nDCG@10 {alone:.1%}")
print(f"with reranker           {mine:.1%} at n = {CANDIDATES} (ceiling {limit:.1%})")
print(f"best depth              n = {DEPTHS[best]} ({ours[best]:.1%}), n = {PASSAGES}: {ours[-1]:.1%}")
print(f"time at 2 ms per pair   {2 * CANDIDATES} ms per question")
plt.show()
