"""Encoding categorical variables: one-hot, target, hashing.

Six ways to feed a city name into a linear model, scored on the training rows and
on new rows. Plain target encoding promises much more than it delivers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CITIES = 100          # number of categories
EFFECT = 1.0          # how much the category matters (0 = pure noise)
SMOOTHING = 2.0       # m: every category gets m pretend rows at the global mean
BUCKETS = 32          # columns used by the hashing trick
N = 600               # training rows
REPEATS = 20          # datasets to average over
FOLDS = 5
SEED = 1

share = (np.arange(CITIES) + 3.0)**-0.8     # a few big cities, a long tail of small ones
share /= share.sum()


def make_data(rng):
    """outcome = x + effect of the city + noise"""
    effect = EFFECT * rng.normal(size=CITIES)
    city = rng.choice(CITIES, N, p=share)
    x = rng.normal(size=N)
    return effect, city, x, x + effect[city] + rng.normal(size=N)


def city_means(city, y, m=0.0):
    """(sum of the city's outcomes + m * global mean) / (rows + m)"""
    rows = np.bincount(city, minlength=CITIES)
    total = np.bincount(city, weights=y, minlength=CITIES)
    with np.errstate(invalid="ignore"):
        return np.where(rows + m > 0, (total + m * y.mean()) / (rows + m), y.mean())


def out_of_fold(city, y, m):
    """The code of each row is computed without its own fold, so its outcome is not in it."""
    fold = np.arange(N) % FOLDS
    code = np.empty(N)
    for k in range(FOLDS):
        code[fold == k] = city_means(city[fold != k], y[fold != k], m)[city[fold == k]]
    return code


def one_column(x, y, code_rows, code_city):
    """y ~ 1 + x + code. Returns (slope of x, what the model adds for each city, fitted values)."""
    A = np.c_[np.ones(N), x, code_rows]
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    return w[1], w[0] + w[2] * code_city, A @ w


def dummies(x, y, group, n_groups, group_of_city):
    """One 0/1 column per group. The slope comes from the variation inside the groups."""
    G = np.eye(n_groups)[group]
    rows = np.maximum(G.sum(0), 1)
    xm, ym = G.T @ x / rows, G.T @ y / rows
    inside = x - xm[group]
    slope = inside @ y / (inside @ inside)
    level = np.where(G.sum(0) > 0, ym - slope * xm, y.mean() - slope * x.mean())  # unseen: average level
    return slope, level[group_of_city], slope * x + level[group]


def r2(effect, y, slope, level, fitted):
    """R² on the training rows, and exactly on new rows (x and noise have variance 1)."""
    train = 1 - np.sum((y - fitted)**2) / np.sum((y - y.mean())**2)
    error = (1 - slope)**2 + share @ (effect - level)**2 + 1
    return train, 1 - error / (2 + share @ (effect - share @ effect)**2)


# --- compute ------------------------------------------------------------
names = ["no column", "alphabet\ncode", "one-hot", "target,\nplain", "target,\nout-of-fold", "hashed"]
scores = np.zeros((REPEATS, len(names), 2))
for r in range(REPEATS):
    rng = np.random.default_rng(SEED + r)
    effect, city, x, y = make_data(rng)
    alphabet = rng.permutation(CITIES) / CITIES
    bucket = rng.integers(BUCKETS, size=CITIES)      # what a hash function does: a fixed random bucket
    plain, smooth = city_means(city, y), city_means(city, y, SMOOTHING)
    models = [one_column(x, y, np.zeros(N), np.zeros(CITIES)),
              one_column(x, y, alphabet[city], alphabet),
              dummies(x, y, city, CITIES, np.arange(CITIES)),
              one_column(x, y, plain[city], plain),
              one_column(x, y, out_of_fold(city, y, SMOOTHING), smooth),
              dummies(x, y, bucket[city], BUCKETS, bucket)]
    scores[r] = [r2(effect, y, *model) for model in models]
    if r == 0:
        first = effect, np.bincount(city, minlength=CITIES), plain, smooth, y.mean()
train, new = scores.mean(0).T

# --- draw ---------------------------------------------------------------
fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
effect, rows, plain, smooth, overall = first
order = np.argsort(-rows, kind="stable")
order = order[rows[order] > 0]
order = order[np.linspace(0, len(order) - 1, min(40, len(order))).round().astype(int)]
pos = np.arange(len(order))
a.axhline(overall, color="0.5", ls="--", lw=1, label="global mean")
a.vlines(pos, plain[order], smooth[order], color="C1", alpha=0.5, lw=1)
a.scatter(pos, effect[order], marker="_", s=90, color="k", label="true average of the city")
a.scatter(pos, plain[order], s=18, color="C1", label="plain average of its rows")
a.scatter(pos, smooth[order], s=22, color="C2", label=f"smoothed, m = {SMOOTHING:g}")
step = max(1, len(order) // 8)
a.set(title="the number that replaces each city", ylabel="average outcome", xlabel="cities, most rows to fewest rows",
      xticks=pos[::step], xticklabels=[f"n={rows[c]}" for c in order[::step]])
a.set_ylim(top=a.get_ylim()[1] * 1.2)
a.legend(ncols=4, loc="upper center", frameon=True)

at = np.arange(len(names))
for offset, values, color, label in [(-0.2, train, "#a8cbf3", "training rows"), (0.2, new, "C0", "new rows")]:
    b.bar_label(b.bar(at + offset, values, 0.38, color=color, label=label), fmt="%.2f", fontsize=8.5)
b.set(title=f"R² of the linear model, average of {REPEATS} datasets", xticks=at, xticklabels=names, ylim=(min(0, new.min()), 1))
b.legend()

print(f"{'encoding':<22}{'train R²':>9}{'new R²':>9}")
for name, t, v in zip(names, train, new):
    print(f"{' '.join(name.split()):<22}{t:>9.2f}{v:>9.2f}")
print(f"chance that a city shares its hash bucket: {1 - (1 - 1 / BUCKETS)**(CITIES - 1):.0%}")
plt.show()
