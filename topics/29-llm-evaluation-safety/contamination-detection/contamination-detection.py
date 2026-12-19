"""Contamination detection: did the model see the test?

Simulates the token log-probabilities of 400 documents (half of them were in the
training data) and tries to tell the two groups apart with Min-K% Prob and perplexity.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 20          # % of tokens kept, the least likely ones (1-100; 100 = plain perplexity)
COPIES = 3      # how often each seen document was in the training data (0-20)
TOKENS = 128    # document length (16-512)
VARIETY = 0.8   # variety of document types (0-1): how much the easy tokens differ between documents
SEED = 14
DOCS = 400
KS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 65, 80, 100]


def token_logprobs(seen, doc_type, rng):
    """Toy language model: log p of every token, one row per document, sorted from hardest to easiest."""
    n = len(seen)
    memorised = np.where(seen, 1 - 1 / (1 + 0.1 * COPIES), 0)[:, None]      # 0 = not at all, 1 = fully
    type_factor = np.exp(1.5 * VARIETY * (2 * doc_type - 1))[:, None]       # boilerplate < 1 < rare jargon
    # 20% hard tokens (names, numbers, ...): very surprising, and memorisation helps them most
    hard = -(1.5 + 4 * rng.exponential(size=(n, TOKENS))) * (1 - memorised)
    # 80% easy tokens: always predictable, how much depends on the type of document
    easy = -(0.05 + 0.4 * abs(rng.normal(size=(n, TOKENS)))) * type_factor * (1 - memorised / 3)
    is_hard = rng.random((n, TOKENS)) < 0.2
    return np.sort(np.where(is_hard, hard, easy), axis=1)


def min_k(logprobs, k):
    """Average log-probability of the k% least likely tokens (rows are sorted). k = 100: minus log perplexity."""
    keep = max(1, int(logprobs.shape[1] * k / 100 + 0.5))
    return logprobs[:, :keep].mean(axis=1)


def auroc(seen_scores, unseen_scores):
    """Chance that a random seen document scores higher than a random unseen one (ties count half)."""
    diff = seen_scores[:, None] - unseen_scores[None, :]
    return np.mean((diff > 0) + 0.5 * (diff == 0))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
seen = np.arange(DOCS) % 2 == 0
doc_type = rng.random(DOCS)
logprobs = token_logprobs(seen, doc_type, rng)

score = min_k(logprobs, K)
curve = [auroc(min_k(logprobs[seen], k), min_k(logprobs[~seen], k)) for k in KS]
auc_k, auc_perplexity = auroc(score[seen], score[~seen]), curve[-1]

# an example pair: the first seen document and the unseen document with the most similar type
example_seen = 0
example_unseen = np.argmin(np.where(seen, np.inf, abs(doc_type - doc_type[0])))

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 9), layout="constrained")
percentile = (np.arange(TOKENS) + 0.5) / TOKENS * 100
top.axvspan(0, K, color="C3", alpha=0.15, label=f"tokens used: lowest {K}%")
for doc, color, name in [(example_unseen, "C1", "an unseen document"), (example_seen, "C0", "a seen document")]:
    top.plot(percentile, logprobs[doc], color=color, lw=2, label=name)
    top.plot([0, K], [score[doc]] * 2, "--", color=color, label=f"its Min-{K}% score: {score[doc]:.2f}")
top.set(title="two documents of a similar type", xlabel="tokens sorted by log-probability (percentile)",
        ylabel="log p(token)", xlim=(0, 100), ylim=(-14, 0.3))
top.legend(loc="lower right")

bins = np.linspace(score.min(), score.max(), 29)
middle.hist(score[~seen], bins, color="C1", alpha=0.55, label="never seen (200)")
middle.hist(score[seen], bins, color="C0", alpha=0.55, label="seen in training (200)")
middle.set(title=f"all documents: AUROC = {auc_k:.2f}", xlabel=f"Min-{K}% Prob score (higher = looks seen)",
           ylabel="documents")
middle.legend(loc="upper left")

bottom.semilogx(KS, curve, "C6", lw=2, label="AUROC (k = 100% is plain perplexity)")
bottom.plot(K, auc_k, "o", color="C6", ms=8, label="your k")
bottom.axhline(0.5, color="0.6", ls="--", label="chance")
bottom.set(title="which share of the tokens to keep?", xlabel="k (% of tokens kept, log scale)", ylabel="AUROC",
           xlim=(1, 105), ylim=(0.35, 1.02), xticks=[1, 2, 5, 10, 20, 50, 100],
           xticklabels=["1%", "2%", "5%", "10%", "20%", "50%", "100%"])
bottom.minorticks_off()
bottom.legend(loc="lower center", ncols=3)

print(f"AUROC Min-{K}%{'':<14}{auc_k:.3f}")
print(f"AUROC perplexity (k=100%)  {auc_perplexity:.3f}")
print(f"best k                     {KS[int(np.argmax(curve))]}%")
print(f"hard tokens per document   about {0.2 * TOKENS:.0f}")
plt.show()
