"""Hybrid search & rank fusion: weighted sums against reciprocal rank fusion.

Simulates a keyword engine and a dense engine that fail on different queries,
merges their scores in two ways and measures how often the right document is near the top.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUSION = "sum"          # what the left plot shows: sum, rrf
ALPHA = 0.5             # weight of the dense score in the weighted sum, 0 to 1
K = 60                  # constant of reciprocal rank fusion
KEYWORD_SHARE = 0.5     # share of keyword queries in your query mix
STUFFED_PAGE = False    # add one keyword-stuffed page to every result
QUERY = 7               # which query to draw (even: keyword type, odd: paraphrase type)
SEED = 23

DOCS, QUERIES, ON_TOPIC, TOP = 1000, 300, 20, 5

# --- two simulated engines: document 0 is right, the next 20 are on topic --
rng = np.random.default_rng(SEED)
keyword_type = np.arange(QUERIES) % 2 == 0
dense = rng.normal(0.28, 0.07, (QUERIES, DOCS))
bm25 = np.where(rng.random((QUERIES, DOCS)) < 0.15, rng.gamma(1.5, 1.6, (QUERIES, DOCS)), 0)   # few share a word
topic = slice(1, 1 + ON_TOPIC)
dense[:, topic] = rng.normal(0.46, 0.07, (QUERIES, ON_TOPIC))
bm25[:, topic] = rng.normal(4, 3, (QUERIES, ON_TOPIC))
dense[:, 0] = np.where(keyword_type, rng.normal(0.50, 0.08, QUERIES), rng.normal(0.64, 0.07, QUERIES))
bm25[:, 0] = np.where(keyword_type, rng.normal(13, 3, QUERIES), rng.normal(6, 3.5, QUERIES))
dense, bm25 = dense.clip(0, 1), bm25.clip(0)
if STUFFED_PAGE:
    dense[:, -1], bm25[:, -1] = 0.3, 45


def positions(scores):
    """1 for the best document of each query, 2 for the next, ..."""
    return np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1) + 1


def rescale(scores):
    low, high = scores.min(1, keepdims=True), scores.max(1, keepdims=True)
    return (scores - low) / (high - low)


def weighted_sum(alpha):
    return alpha * rescale(dense) + (1 - alpha) * rescale(bm25)


def rrf(k):
    """A document without any query word is not in the BM25 list at all, so it gets no points there."""
    return np.where(bm25 > 0, 1 / (k + positions(bm25)), 0) + 1 / (k + positions(dense))


def found(scores):
    """Share of queries with the right document in the top 5: keyword type, paraphrase type, your mix."""
    hit = (scores[:, 1:] > scores[:, :1]).sum(1) < TOP
    a, b = hit[keyword_type].mean(), hit[~keyword_type].mean()
    return a, b, KEYWORD_SHARE * a + (1 - KEYWORD_SHARE) * b


# --- compute ------------------------------------------------------------
alphas = np.linspace(0, 1, 21)
curve = np.array([found(weighted_sum(a)) for a in alphas])
methods = {"BM25 alone": found(bm25), "dense alone": found(dense), f"sum, α = {ALPHA}": found(weighted_sum(ALPHA)),
           f"RRF, k = {K}": found(rrf(K))}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "alpha"], ["plane", "bars"]], figsize=(11, 6), width_ratios=[1.1, 1],
                             layout="constrained")
fused = (weighted_sum(ALPHA) if FUSION == "sum" else rrf(K))[QUERY]
x, y = dense[QUERY], bm25[QUERY]
xs, ys = np.meshgrid(np.linspace(0, 0.95, 300), np.linspace(0, max(22, y.max() * 1.05), 300))
if FUSION == "sum":
    plane = ALPHA * (xs - x.min()) / np.ptp(x) + (1 - ALPHA) * ys / y.max()
else:                                                          # position a new document would get at each point
    place = lambda values, v: 1 + len(values) - np.searchsorted(np.sort(values), v, side="right")
    plane = np.where(ys > 0, 1 / (K + place(y, ys)), 0) + 1 / (K + place(x, xs))
p = ax["plane"]
p.contourf(xs, ys, plane > fused[0], levels=[0.5, 1.5], colors=["C2"], alpha=0.2)
p.plot(x[1 + ON_TOPIC:], y[1 + ON_TOPIC:], ".", color="0.6", ms=3, label="other documents")
p.plot(x[topic], y[topic], "o", color="C0", ms=5, label="on topic")
p.plot(x[0], y[0], "o", color="C1", ms=9, label="right document")
best = np.argsort(-fused)[:TOP]
p.plot(x[best], y[best], "o", mfc="none", color="C2", ms=12, mew=2, label=f"fused top {TOP}")
p.set(xlabel="dense similarity", ylabel="BM25 score", xlim=(0, 0.95),
      title=f"query {QUERY + 1}, {FUSION}: shaded places would beat the right document")
p.legend(loc="upper left")

a = ax["alpha"]
for column, color, name, lw in [(0, "C3", "keyword queries", 1.5), (1, "C6", "paraphrase queries", 1.5),
                                (2, "C2", "your mix", 2.8)]:
    a.plot(alphas, curve[:, column], color=color, lw=lw, label=name)
a.axhline(found(rrf(K))[2], color="C0", ls="--", label=f"RRF, k = {K}, your mix")
a.plot(ALPHA, found(weighted_sum(ALPHA))[2], "ko", mfc="none", ms=11)
a.set(xlabel="weight of the dense score α", ylabel=f"right document in top {TOP}", ylim=(0, 1.04))
a.legend(loc="lower center", ncols=2)
for j, color in enumerate(["C3", "C6", "C2"]):
    bars = ax["bars"].bar(np.arange(4) + 0.26 * (j - 1), [m[j] for m in methods.values()], 0.24, color=color)
    ax["bars"].bar_label(bars, fmt=lambda v: f"{v:.0%}", fontsize=8)
ax["bars"].set(xticks=range(4), xticklabels=list(methods), ylabel=f"right document in top {TOP}", ylim=(0, 1.12))

print(f"right document in the top {TOP}: keyword queries, paraphrase queries, your mix")
for name, (a, b, c) in methods.items():
    print(f"{name:<16}{a:>5.0%}{b:>6.0%}{c:>6.0%}")
print(f"best α          {alphas[curve[:, 2].argmax()]:.2f} ({curve[:, 2].max():.0%})")
plt.show()
