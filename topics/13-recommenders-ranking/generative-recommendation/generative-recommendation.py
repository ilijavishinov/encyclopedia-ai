"""Generative recommendation with semantic IDs.

Spells every item as a short code (residual k-means on its content vector) and
predicts the next item token by token. Compares this with a model that knows
items only by arbitrary IDs, for small and large amounts of data.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRANSITIONS = 1000    # observed pairs (item -> next item)
K = 6                 # codewords per level
LEVELS = 3            # tokens per item (1 to 3)
BEAM = 20             # prefixes kept at every step of the generation
SHUFFLE = False       # give every item the code of a random other item
SEED = 5
ITEMS, TOP, SMOOTH = 300, 10, 3.0

rng = np.random.default_rng(SEED)

# --- a toy world: the next item is a nearby, popular one; 15% of items are new ---
centres = rng.uniform(-2, 2, (8, 2))
x = centres[rng.integers(0, 8, ITEMS)] + rng.normal(0, 0.35, (ITEMS, 2))
popularity = np.exp(rng.normal(0, 0.7, ITEMS))
new = rng.random(ITEMS) < 0.15
distance2 = lambda a, b: ((a[:, None] - b)**2).sum(-1)
truth = np.exp(-distance2(x, x) / 0.245) * popularity
np.fill_diagonal(truth, 0)
truth /= truth.sum(1, keepdims=True)

old = np.flatnonzero(~new)                                # new items never occur in the data
cumulative = np.cumsum(truth[:, old] / truth[:, old].sum(1, keepdims=True), axis=1)
source = rng.choice(old, 30000)
target = old[np.minimum((cumulative[source] < rng.random((30000, 1))).sum(1), len(old) - 1)]


def semantic_ids():
    """Residual k-means: each level clusters what the previous levels have left over."""
    rest, codes, books = x.copy(), [], []
    for _ in range(LEVELS):
        book = rest[rng.permutation(ITEMS)[:K]].copy()
        for _ in range(25):
            token = distance2(rest, book).argmin(1)
            for k in range(K):
                if (token == k).any():
                    book[k] = rest[token == k].mean(0)
        token = distance2(rest, book).argmin(1)
        codes.append(token)
        books.append(book)
        rest = rest - book[token]
    return np.array(codes).T, books


def prefixes(codes):
    """Number every prefix of every code: level 0 is empty, level l has K**l possible prefixes."""
    pre = [np.zeros(ITEMS, int)]
    for token in codes.T:
        pre.append(pre[-1] * K + token)
    return pre


def fit_semantic(codes, n):
    """P(token | prefix, code of the last item): counts that back off from a long to a short context."""
    pre, tables, depth = prefixes(codes), [], min(2, LEVELS)
    for level in range(LEVELS):
        counts = np.zeros((1, K**level, K))               # start: how many items lie below each prefix
        np.add.at(counts, (0, pre[level], codes[:, level]), 1)
        total = counts.sum(-1, keepdims=True)
        p = np.where(total > 0, counts / np.maximum(total, 1), 1 / K)
        for d in range(depth + 1):                        # context = the first d tokens of the last item
            counts = np.zeros((K**d, K**level, K))
            np.add.at(counts, (pre[d][source[:n]], pre[level][target[:n]], codes[target[:n], level]), 1)
            parent = p if d == 0 else np.repeat(p, K, axis=0)
            p = (counts + SMOOTH * parent) / (counts.sum(-1, keepdims=True) + SMOOTH)
        tables.append(p)
    # items with the same code: share the probability by popularity; a new item counts as average
    weight = 1.0 + np.bincount(target[:n], minlength=ITEMS)
    leaf = pre[LEVELS]
    known = np.bincount(leaf[~new], minlength=K**LEVELS)
    mean = np.bincount(leaf[~new], weight[~new], K**LEVELS) / np.maximum(known, 1)
    weight[new] = np.where(known > 0, mean, 1)[leaf[new]]
    share = weight / np.bincount(leaf, weight, K**LEVELS)[leaf]
    return pre, depth, tables, share


def generate(model, beam):
    """Scores of all items for every possible last item, with a beam search over the tokens."""
    pre, depth, tables, share = model
    context = pre[depth]
    p = np.ones((ITEMS, 1))                               # probability of every prefix
    for level, table in enumerate(tables):
        p = (p[:, :, None] * table[context]).reshape(ITEMS, -1)
        if p.shape[1] > beam:                             # keep only the best prefixes
            p = np.where(p >= np.sort(p, axis=1)[:, [-beam]], p, 0)
    scores = p[:, pre[LEVELS]] * share
    np.fill_diagonal(scores, 0)
    return scores


def arbitrary_ids(n):
    """One independent row of counts per item, backed off to overall popularity."""
    counts = np.zeros((ITEMS, ITEMS))
    np.add.at(counts, (source[:n], target[:n]), 1)
    scores = (counts + SMOOTH * counts.sum(0) / n) / (counts.sum(1, keepdims=True) + SMOOTH)
    np.fill_diagonal(scores, 0)
    return scores


def hit_rate(scores, among=None):
    """Probability that the true next item is in the top 10 (optionally: among the new items only)."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :TOP]
    good = np.take_along_axis(scores, top, 1) > 0
    weight = truth if among is None else truth * among
    return (np.take_along_axis(weight, top, 1) * good).sum() / weight.sum()


# --- compute ------------------------------------------------------------
codes, books = semantic_ids()
shuffled = codes[rng.permutation(ITEMS)]
used = shuffled if SHUFFLE else codes
model = fit_semantic(used, TRANSITIONS)
scores = generate(model, BEAM)
by_id = arbitrary_ids(TRANSITIONS)

sizes = [100, 200, 500, 1000, 2000, 5000, 10000, 30000]
everything = K**LEVELS
curves = {"semantic IDs": [hit_rate(generate(fit_semantic(codes, n), everything)) for n in sizes],
          "arbitrary IDs": [hit_rate(arbitrary_ids(n)) for n in sizes],
          "shuffled codes": [hit_rate(generate(fit_semantic(shuffled, n), everything)) for n in sizes]}
first_tokens = model[2][0][model[0][model[1]], 0]          # P(first token of the next item), for every last item
last = old[first_tokens[old].max(1).argmin()]             # draw the item whose continuation is least certain
recommended = np.argsort(-scores[last])[:TOP]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["token", "curve"]], figsize=(9, 9), height_ratios=[1.7, 1],
                             layout="constrained")
palette = [f"C{k}" for k in (0, 1, 2, 3, 4, 5, 6, 7)]
ax["map"].scatter(*x.T, s=10 + 18 * popularity, c=[palette[k] for k in used[:, 0]], lw=0, alpha=0.85)
ax["map"].scatter(*x[new].T, s=14 + 22 * popularity[new], facecolor="none", edgecolor="0.4",
                  label="new item, not in the data")
ax["map"].scatter(*x[recommended].T, s=190, facecolor="none", edgecolor="k", lw=1.6, label="recommended")
ax["map"].plot(*x[last], "*", color="C7", ms=20, mec="white", label="last item seen")
code = ", ".join(str(c + 1) for c in used[last])
ax["map"].set(title=f"items in content space, colour = first token; code of the last item: ({code})",
              aspect="equal", adjustable="datalim")
ax["map"].legend(loc="best")
ax["token"].bar(range(1, K + 1), first_tokens[last], color=palette[:K])
ax["token"].set(title="first token of the next item", xlabel="token", ylabel="probability", ylim=(0, 1))
for (name, values), color in zip(curves.items(), ["C0", "C1", "C4"]):
    ax["curve"].semilogx(sizes, values, "o-", ms=3, color=color, label=name)
ax["curve"].axhline(hit_rate(truth), color="0.5", ls="--", label="best possible")
ax["curve"].plot(TRANSITIONS, hit_rate(scores), "o", color="C7", ms=9)
ax["curve"].set(title="hit rate@10 against the amount of data", xlabel="observed transitions",
                ylim=(0, 1.5 * hit_rate(truth)))
ax["curve"].legend()

print(f"{TRANSITIONS} transitions, {K} codewords x {LEVELS} levels, beam {BEAM}")
print(f"codes in use              {len(np.unique(used, axis=0))} of {K**LEVELS} for {ITEMS} items")
print(f"hit rate@10               {hit_rate(scores):.1%}")
print(f"  arbitrary IDs           {hit_rate(by_id):.1%}")
print(f"  best possible           {hit_rate(truth):.1%}")
print(f"new items found           {hit_rate(scores, new):.1%}   (arbitrary IDs: {hit_rate(by_id, new):.1%})")
plt.show()
