"""XGBoost, LightGBM & CatBoost: the three tricks.

1. Score a split from sums of gradients, using a histogram and a gradient-based sample (GOSS).
2. Grow a tree leaf by leaf instead of level by level.
3. Replace a category by the average label of earlier rows only, so labels do not leak.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LAMBDA = 1                # shrinks leaf values
GAMMA = 2                 # fee per split
BINS = 16                 # histogram bins
GOSS = True               # look at 20% large-gradient rows + a random 10%
LEAVES = 8
MIN_ROWS = 5              # minimum rows per leaf
ROWS_PER_CATEGORY = 4
PRIOR = 1.0               # weight of the overall mean in the category encoding
SIGNAL = 0.0              # real difference between categories, 0 to 1
SEED = 1

rng = np.random.default_rng(SEED)
sigmoid = lambda z: 1 / (1 + np.exp(-z))


# --- 1. score one split --------------------------------------------------
def make_node(n=400):
    """Rows of one node in the middle of boosting: score F so far, new feature x (sorted), label y."""
    x, F = np.sort(rng.uniform(size=n)), rng.normal(0, 1.6, n)
    y = rng.uniform(size=n) < sigmoid(F + np.where(x > 0.62, 1.3, -0.6))
    p = sigmoid(F)
    return x, p - y, p * (1 - p)           # gradient and second derivative of the log loss


def goss_weights(g, a=0.2, b=0.1):
    """1 for the largest gradients, (1-a)/b for a random sample of the others, 0 for the rest."""
    n, order = len(g), np.argsort(-abs(g))
    weight = np.zeros(n)
    weight[order[:int(a * n)]] = 1
    weight[rng.choice(order[int(a * n):], int(b * n), replace=False)] = (1 - a) / b
    return weight


def gain(g, h):
    """Loss reduction (before the fee) of a cut after each row but the last."""
    G, H = g.cumsum(), h.cumsum()
    score = lambda G, H: G**2 / (H + LAMBDA + 1e-9)
    return 0.5 * (score(G, H) + score(G[-1] - G, H[-1] - H) - score(G[-1], H[-1]))[:-1]


def choose_cut(g, h):
    """Row index after which to cut, looking only at histogram edges and (with GOSS) at sampled rows."""
    weight = goss_weights(g) if GOSS else np.ones(len(g))
    estimate = gain(weight * g, weight * h)
    edges = np.unique(np.round(np.arange(1, BINS) * len(g) / BINS).astype(int) - 1)
    return weight, estimate, edges, edges[estimate[edges].argmax()]


x, g, h = make_node()
exact = gain(g, h)
weight, estimate, edges, cut = choose_cut(g, h)
leaf_value = lambda side: -(weight * g)[side].sum() / ((weight * h)[side].sum() + LAMBDA + 1e-9)
left = np.arange(len(x)) <= cut
share = []
for _ in range(100):
    _, g2, h2 = make_node()
    share.append(gain(g2, h2)[choose_cut(g2, h2)[3]] / gain(g2, h2).max())


# --- 2. leaf-wise or depth-wise growth -----------------------------------
def best_split(total, a, b):
    """Best cut of the sorted rows a..b-1 for squared error, from prefix sums."""
    i = np.arange(a + MIN_ROWS, b - MIN_ROWS + 1)
    if not len(i):
        return 0, None
    score = lambda lo, hi: (total[hi] - total[lo]) ** 2 / (hi - lo)
    gains = score(a, i) + score(i, b) - score(a, b)
    return gains.max(), i[gains.argmax()]


def grow(y, leafwise, max_leaves=32):
    """List of trees with 1, 2, 3, ... leaves. A leaf is (start, end, depth, gain, cut)."""
    total = np.r_[0, y.cumsum()]
    leaves = [(0, len(y), 0, *best_split(total, 0, len(y)))]
    trees = [list(leaves)]
    while len(leaves) < max_leaves and any(l[3] > 1e-12 for l in leaves):
        candidates = [l for l in leaves if l[3] > 1e-12]
        if leafwise:
            pick = max(candidates, key=lambda l: l[3])             # largest gain anywhere
        else:
            pick = min(candidates, key=lambda l: (l[2], l[0]))     # finish the current level first
        a, b, depth, _, i = pick
        leaves.remove(pick)
        leaves += [(a, i, depth + 1, *best_split(total, a, i)), (i, b, depth + 1, *best_split(total, i, b))]
        trees.append(sorted(leaves))
    return trees


def predict(tree, xtrain, ytrain, xnew):
    starts = [l[0] for l in tree[1:]]
    cuts = [(xtrain[s - 1] + xtrain[s]) / 2 for s in starts]
    values = np.array([ytrain[l[0]:l[1]].mean() for l in tree])
    return values[np.searchsorted(cuts, xnew)]


busy = lambda x: 1.2 * np.sin(3 / (1.06 - x))        # quiet on the left, busy on the right
xs, xt = np.sort(rng.uniform(size=400)), np.sort(rng.uniform(size=2000))
ys, yt = busy(xs) + rng.normal(0, 0.15, 400), busy(xt) + rng.normal(0, 0.15, 2000)
trees = {"leaf-wise": grow(ys, True), "depth-wise": grow(ys, False)}


# --- 3. target statistics for a categorical feature ----------------------
def auc(value, label):
    """Chance that a random positive has a larger value than a random negative (ties count half)."""
    _, where, count = np.unique(value, return_inverse=True, return_counts=True)
    rank = (count.cumsum() - (count - 1) / 2)[where]
    n1 = label.sum()
    return (rank[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1))


def encode(rows_per_category, rows=4000):
    """AUC of the encoded feature: plain on training rows, ordered on training rows, plain on new rows."""
    k = max(1, round(rows / rows_per_category))
    rate = 0.5 + SIGNAL * 0.45 * rng.uniform(-1, 1, k)
    category = rng.permutation(np.arange(k * rows_per_category) % k)
    y, y_new = rng.uniform(size=(2, len(category))) < rate[category]
    mean = y.mean()
    total, count, ordered = np.zeros(k), np.zeros(k), np.full(len(y), mean)
    for i, c in enumerate(category):                 # each row sees only the rows before it
        if count[c] + PRIOR > 0:
            ordered[i] = (total[c] + PRIOR * mean) / (count[c] + PRIOR)
        total[c] += y[i]
        count[c] += 1
    plain = ((total + PRIOR * mean) / (count + PRIOR))[category]
    return auc(plain, y), auc(ordered, y), auc(plain, y_new)


sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 45, 60]
curves = np.array([encode(m) for m in sizes])
plain, ordered, new = encode(ROWS_PER_CATEGORY)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
groups = [(weight == 0, "0.85", "ignored"), (weight == 1, "C1", "used"),
          (weight > 1, "C2", "sampled, counts ×8")]
for rows, color, name in groups:
    if rows.any():
        ax[0, 0].scatter(x[rows], g[rows], s=9, color=color, label=name)
if estimate[cut] > GAMMA:
    ax[0, 0].hlines([leaf_value(left), leaf_value(~left)], [0, x[cut]], [x[cut], 1],
                    color="C6", lw=3, label="leaf values w*")
    ax[0, 0].axvline(x[cut], color="k", ls="--", lw=1)
ax[0, 0].set(title="one node: gradients and new leaf values", xlabel="feature x",
             ylabel="gradient g", ylim=(-2, 1.9))
ax[0, 0].legend(ncols=2, loc="lower left")
ax[0, 1].plot(x[:-1], exact, label="exact")
if GOSS:
    ax[0, 1].plot(x[:-1], estimate, "C2", lw=1, label="GOSS estimate")
ax[0, 1].plot(x[edges], estimate[edges], "C3o", ms=5, label="histogram edges")
ax[0, 1].axhline(GAMMA, color="C7", ls="--", label="fee γ")
ax[0, 1].set(title="loss reduction of every possible cut", xlabel="threshold")
ax[0, 1].legend()
for (name, sequence), color in zip(trees.items(), ["C0", "C1"]):
    errors = [np.mean((yt - predict(t, xs, ys, xt)) ** 2) for t in sequence]
    ax[1, 0].plot(range(1, len(errors) + 1), errors, color, label=f"{name}, test rows")
ax[1, 0].axhline(0.15**2, color="k", ls=":", label="noise floor")
ax[1, 0].axvline(LEAVES, color="0.6", ls="--")
ax[1, 0].set(title="which leaf to split next?", xlabel="number of leaves", ylabel="mean squared error")
ax[1, 0].legend()
names = [("plain, training rows", "C7"), ("ordered, training rows", "C0"), ("new rows (the truth)", "C2")]
for j, (name, color) in enumerate(names):
    ax[1, 1].plot(sizes, curves[:, j], color, marker=".", label=name)
ax[1, 1].axvline(ROWS_PER_CATEGORY, color="0.6", ls="--")
ax[1, 1].set(title="encoding a category by its average label", xlabel="rows per category", ylabel="AUC")
ax[1, 1].legend()

print(f"best exact cut      x = {x[exact.argmax()]:.3f}, gain {exact.max():.1f}")
print(f"chosen cut          x = {x[cut]:.3f}, true gain {exact[cut]:.1f} ({exact[cut] / exact.max():.0%})")
print(f"average over nodes  {np.mean(share):.0%} of the exact gain, "
      f"from {(weight > 0).sum()} rows and {len(edges)} cuts")
for name, sequence in trees.items():
    tree = sequence[min(LEAVES, len(sequence)) - 1]
    error = np.mean((yt - predict(tree, xs, ys, xt)) ** 2)
    depth = max(l[2] for l in tree)
    print(f"{name:<11} tree    {len(tree)} leaves, {depth} levels deep, test MSE {error:.3f}")
print(f"category encoding   AUC plain {plain:.3f}, ordered {ordered:.3f}, new rows {new:.3f}")
plt.show()
