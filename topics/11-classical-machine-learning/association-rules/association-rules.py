"""Association rules with the Apriori algorithm.

Simulates shopping baskets with a few hidden "recipes", finds all frequent itemsets
level by level, and turns them into rules ranked by support, confidence or lift.
"""
from itertools import combinations
from math import comb

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BASKETS = 1500
MIN_SUPPORT = 0.03
MIN_CONFIDENCE = 0.4
RANK_BY = "lift"      # lift, confidence, support
SEED = 3

ITEMS = ["milk", "bread", "eggs", "pasta", "tomato", "basil", "chips", "salsa", "beer",
         "coffee", "croissant", "jam", "wine", "cheese", "apples", "yogurt"]
POPULAR = {"milk": 0.45, "bread": 0.4, "eggs": 0.22, "apples": 0.18, "yogurt": 0.15}   # others: 0.05
RECIPES = [["pasta", "tomato", "basil"], ["chips", "salsa", "beer"], ["coffee", "croissant", "jam"],
           ["wine", "cheese"]]


def make_baskets(rng):
    """True/False table, baskets x items: random single items, plus whole recipes now and then."""
    table = rng.random((BASKETS, len(ITEMS))) < [POPULAR.get(item, 0.05) for item in ITEMS]
    for recipe in RECIPES:
        cooking = rng.random(BASKETS) < 0.12                       # 12% of the baskets follow the recipe
        for item in recipe:
            table[:, ITEMS.index(item)] |= cooking & (rng.random(BASKETS) < 0.85)   # and may forget an item
    return table


def apriori(table, min_support):
    """Support of every frequent itemset, and the number of (counted, frequent) sets of each size."""
    support, counts = {}, []
    candidates = [(i,) for i in range(table.shape[1])]
    while candidates:
        # support of a candidate = share of baskets that contain all of its items
        level = {c: table[:, c].all(1).mean() for c in candidates}
        level = {c: s for c, s in level.items() if s >= min_support}
        counts.append((len(candidates), len(level)))
        support |= level
        # join two sets that differ only in the last item, e.g. (1, 4) + (1, 7) -> (1, 4, 7) ...
        joined = [a + b[-1:] for a, b in combinations(sorted(level), 2) if a[:-1] == b[:-1]]
        # ... and prune: if any smaller subset is rare, the larger set must be rare too
        candidates = [c for c in joined if all(sub in level for sub in combinations(c, len(c) - 1))]
    return support, counts


def make_rules(support, min_confidence):
    """Split every frequent itemset S into A => B (A and B together are S)."""
    rules = []
    for S, s in support.items():
        for size in range(1, len(S)):
            for A in combinations(S, size):
                B = tuple(i for i in S if i not in A)
                confidence = s / support[A]
                if confidence >= min_confidence:
                    rules.append({"A": A, "B": B, "support": s, "confidence": confidence,
                                  "lift": confidence / support[B]})
    return rules


def text(rule):
    side = lambda items: "{" + ", ".join(ITEMS[i] for i in items) + "}"
    return f"{side(rule['A'])} ⇒ {side(rule['B'])}"


# --- compute ------------------------------------------------------------
table = make_baskets(np.random.default_rng(SEED))
support, counts = apriori(table, MIN_SUPPORT)
rules = sorted(make_rules(support, MIN_CONFIDENCE), key=lambda r: -r[RANK_BY])
top = rules[:10]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["rules", "sizes"], ["top", "top"]], figsize=(9.5, 7.5),
                             width_ratios=[1.6, 1], layout="constrained")
if rules:
    x, y, lift = np.array([[r["support"], r["confidence"], r["lift"]] for r in rules[::-1]]).T
    dots = ax["rules"].scatter(x, y, c=lift, vmin=0, s=28, edgecolor="white", lw=0.4)
    fig.colorbar(dots, ax=ax["rules"], label="lift")
    best = top[0]
    ax["rules"].annotate("#1", (best["support"], best["confidence"]), xytext=(7, 3), textcoords="offset points",
                         weight="bold")
ax["rules"].set(title=f"all {len(rules)} rules", xlabel="support", ylabel="confidence")

sizes = np.arange(1, len(counts) + 1)
ax["sizes"].bar(sizes - 0.27, [comb(len(ITEMS), k) for k in sizes], 0.27, color="0.75", label="possible")
ax["sizes"].bar(sizes, [c for c, _ in counts], 0.27, color="C0", label="counted")
ax["sizes"].bar(sizes + 0.27, [f for _, f in counts], 0.27, color="C1", label="frequent")
ax["sizes"].set(title="itemsets by size", xlabel="items in the set", xticks=sizes, yscale="log")
ax["sizes"].legend(loc="upper left")

ax["top"].barh(range(len(top)), [r[RANK_BY] for r in top], color="C0")
for i, r in enumerate(top):
    ax["top"].text(r[RANK_BY], i, f"  supp {r['support']:.3f}, conf {r['confidence']:.2f}, lift {r['lift']:.2f}",
                   va="center", fontsize=8.5)
ax["top"].set(title=f"top rules by {RANK_BY}", xlabel=RANK_BY, yticks=range(len(top)),
              yticklabels=[f"{text(r)}  #{i + 1}" for i, r in enumerate(top)])
ax["top"].margins(x=0.45)
ax["top"].invert_yaxis()

print(f"frequent itemsets   {len(support)}, by size " + " / ".join(str(f) for _, f in counts if f))
print(f"candidates counted  {sum(c for c, _ in counts)} of {2 ** len(ITEMS) - 1:,} possible itemsets")
print(f"rules               {len(rules)} with confidence of at least {MIN_CONFIDENCE}")
for i, r in enumerate(top[:5]):
    print(f"#{i + 1} {text(r):<42} support {r['support']:.3f}  confidence {r['confidence']:.2f}  lift {r['lift']:.2f}")
plt.show()
