"""Relational deep learning: predict from a whole database instead of one table.

Simulates a shop (customers, products, orders), follows the foreign keys 0 to 3 hops away
from a customer and predicts who orders again within 30 days. Also shows what happens
when the model is allowed to see rows from the future.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RATED = 0.25        # share of orders that get a rating
CUSTOMERS, PRODUCTS, DAYS = 400, 40, 240
TRAIN_DATES, TEST_DATES = [60, 90, 120, 150], [180, 195, 210]
HARM = 3.0          # how strongly a bad product keeps its buyer away
SEED = 1

rng = np.random.default_rng(SEED)


def make_shop():
    """Most products have one bad phase. Whoever buys then gets unhappy and orders less for a while."""
    region, joined = rng.integers(0, 3, CUSTOMERS), rng.integers(0, 60, CUSTOMERS)
    habit = np.log(0.09) + 0.4 * (region - 1) + rng.normal(0, 0.5, CUSTOMERS)
    category, price = np.arange(PRODUCTS) % 4, rng.lognormal(0, 0.5, PRODUCTS)
    bad_from = np.where(rng.random(PRODUCTS) < 0.8, rng.integers(0, DAYS - 30, PRODUCTS), 9999)
    bad_to = bad_from + rng.integers(50, 90, PRODUCTS)
    taste = rng.gamma(0.6, 1, (CUSTOMERS, 4))[:, category] * rng.lognormal(0, 0.5, PRODUCTS) + 1e-9
    anger, orders = np.zeros(CUSTOMERS), []
    for day in range(DAYS):
        anger *= np.exp(-1 / 60)
        buys = (rng.random(CUSTOMERS) < np.exp(habit - anger)) & (day >= joined)
        for c in np.flatnonzero(buys):
            p = rng.choice(PRODUCTS, p=taste[c] / taste[c].sum())
            bad = bad_from[p] <= day < bad_to[p]
            stars = rng.integers(1, 3) if bad else rng.integers(4, 6)
            orders.append((c, p, day, stars if rng.random() < RATED else 0))
            anger[c] += HARM * bad
    return region, joined, category, price, np.array(orders).T


def features(T, peek=False):
    """One block of columns per hop. Only rows older than T count, unless we peek."""
    seen = np.ones(len(day), bool) if peek else day < T
    age = np.abs(T - day)
    weight = np.exp(-age / 25) * seen

    def per_customer(x):                                  # SUM(x) ... GROUP BY customer
        return np.bincount(who, x, CUSTOMERS)

    total = per_customer(weight)
    last = np.full(CUSTOMERS, 200.0)
    np.minimum.at(last, who[seen], age[seen])
    own = per_customer(weight * (stars > 0) * (stars - 3)) / (per_customer(weight * (stars > 0)) + 0.3)
    others = np.zeros(len(day))                           # what others said about the product at that time
    for p in range(PRODUCTS):
        a = np.flatnonzero((what == p) & seen)
        r = a[stars[a] > 0]
        near = np.exp(-np.abs(day[a, None] - day[r]) / 15) * (who[a, None] != who[r])
        others[a] = near @ (stars[r] - 3.0) / (near.sum(1) + 0.3)
    hops = [
        [region == 1, region == 2, (T - joined) / 100],
        [np.log1p(per_customer((age <= 30) & seen)), np.log1p(per_customer(seen)), np.exp(-last / 20), own],
        [per_customer(weight * x) / (total + 0.1)
         for x in (price[what], *(category[what] == k for k in (1, 2, 3)))],
        [per_customer(weight * others), per_customer(weight * others) / (total + 0.1)],
    ]
    return [np.column_stack(h) for h in hops]


def orders_again(T):
    return np.bincount(who, (day >= T) & (day < T + 30), CUSTOMERS) > 0


def fit(X, y):
    """Logistic regression by Newton's method: the learned last layer."""
    mean, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mean) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(8):
        p = 1 / (1 + np.exp(-Z @ w))
        w += np.linalg.solve((Z.T * (p * (1 - p))) @ Z + np.eye(len(w)), Z.T @ (y - p) - w)
    return lambda X: w[0] + (X - mean) / sd @ w[1:]


def auc(score, y):
    """Chance that a random returning customer scores higher than a random lost one."""
    above = score[y][:, None] - score[~y]
    return np.mean((above > 0) + 0.5 * (above == 0))


def evaluate(hops, peek_train, peek_test):
    def stack(T, peek):
        return np.hstack(features(T, peek)[:hops + 1])

    model = fit(np.vstack([stack(T, peek_train) for T in TRAIN_DATES]),
                np.concatenate([orders_again(T) for T in TRAIN_DATES]))
    return np.mean([auc(model(stack(T, peek_test)), orders_again(T)) for T in TEST_DATES])


# --- compute ------------------------------------------------------------
region, joined, category, price, (who, what, day, stars) = make_shop()
honest = [evaluate(h, False, False) for h in range(4)]
leaky = [evaluate(h, True, True) for h in range(4)]
real = [evaluate(h, True, False) for h in range(4)]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, layout="constrained")
x = np.arange(4)
left.bar_label(left.bar(x, honest, color="C0"), fmt="%.2f")
left.set(title="only rows older than T", xlabel="hops followed", ylabel="AUC on later dates", ylim=(0.45, 1))
right.bar_label(right.bar(x - 0.2, leaky, 0.4, color="C3", label="test that also sees the future"),
                fmt="%.2f")
right.bar_label(right.bar(x + 0.2, real, 0.4, color="C1", label="real use"), fmt="%.2f")
right.set(title="trained with rows from the future", xlabel="hops followed")
for ax in (left, right):
    ax.axhline(0.5, color="0.4", ls="--", lw=1)
    ax.set_xticks(x, ["0: customer", "1: orders", "2: products", "3: others'\norders"])
right.legend(loc="upper left", ncols=2)

print(f"{len(day)} orders, {np.mean([orders_again(T) for T in TEST_DATES]):.0%} of customers order again\n")
print(f"{'hops':>4}{'AUC':>8}{'leaky test':>13}{'leaky, real use':>18}")
for h in range(4):
    print(f"{h:>4}{honest[h]:>8.3f}{leaky[h]:>13.3f}{real[h]:>18.3f}")
plt.show()
