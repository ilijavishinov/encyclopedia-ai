"""Feature stores: the same feature in training and in use.

Simulated bank customers, some with a fraud. The same two features are joined to the training table
in three ways; the model is then scored on that table and on what the live system would have seen.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
JOIN = "latest"          # latest, at the event, as seen live  (highlighted in the figure)
REFILL = 1               # the online store is refilled every ... hours (0 = stream)
CALLS_AFTER = 6          # calls after a fraud, times the usual rate
PAYMENTS_BEFORE = 3      # payments in the 12 hours before a fraud, times the usual rate
CUSTOMER = 0             # drawn at the top; every third customer has a fraud (0, 3, 6, ...)
SEED = 1

N, END = 3000, 720                      # customers, hours
DAY, WEEK = 24, 168
PAYMENT_RATE, CALL_RATE = 0.12, 0.006   # per hour
rng = np.random.default_rng(SEED)


def events(rate, start, end):
    """Random event times with a constant rate (a Poisson process)."""
    return rng.uniform(start, end, rng.poisson(rate * (end - start)))


def make_customer(i):
    fraud, t = i % 3 == 0, rng.uniform(180, 580)
    payments = events(PAYMENT_RATE * np.exp(rng.normal(0, 0.5)), 0, END)
    calls = events(CALL_RATE, 0, END)
    if fraud:
        payments = np.r_[payments, events(PAYMENT_RATE * (PAYMENTS_BEFORE - 1), t - 12, t)]
        calls = np.r_[calls, events(CALL_RATE * (CALLS_AFTER - 1), t, END)]
    return {"fraud": fraud, "t": t, "payments": np.sort(payments), "calls": np.sort(calls)}


def count(times, t, window):
    """The feature: events in (t - window, t]. It only makes sense together with a time t."""
    return np.searchsorted(times, t, side="right") - np.searchsorted(times, t - window, side="right")


def last_refill(t):
    return REFILL * np.floor(t / REFILL) if REFILL else t


JOINS = {"latest": lambda c: END,
         "at the event": lambda c: c["t"],
         "as seen live": lambda c: last_refill(c["t"])}


def table(moment):
    """One row per customer, with the features as they were at the given moment."""
    rows = [[count(c["payments"], moment(c), DAY), count(c["calls"], moment(c), WEEK)] for c in customers]
    return np.array(rows, float)


def logistic_regression(X, y):
    A, w = np.c_[np.ones(len(X)), X], np.zeros(X.shape[1] + 1)
    for _ in range(12):                                     # Newton's method
        p = 1 / (1 + np.exp(-A @ w))
        H = (A.T * (p * (1 - p))) @ A + 0.1 * np.eye(len(w))
        w += np.linalg.solve(H, A.T @ (y - p) - 0.1 * w)
    return w


def auc(score, y):
    """Chance that a random fraud gets a higher score than a random normal payment (ties count half)."""
    good, bad = np.sort(score[~y]), score[y]
    return (np.searchsorted(good, bad, "left") + np.searchsorted(good, bad, "right")).mean() / (2 * len(good))


# --- compute ------------------------------------------------------------
customers = [make_customer(i) for i in range(N)]
y = np.array([c["fraud"] for c in customers])
train, test = np.arange(N) < N // 2, np.arange(N) >= N // 2
live = table(JOINS["as seen live"])
results = {}
for name, moment in JOINS.items():
    X = table(moment)
    w = logistic_regression(X[train], y[train])
    results[name] = {"test": auc(X[test] @ w[1:], y[test]),
                     "production": auc(live[test] @ w[1:], y[test]),
                     "skew": np.mean((X != live).any(axis=1)), "weights": w[1:]}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), layout="constrained", height_ratios=[1, 1, 1.4])
top, middle, bottom = axes
c, hours = customers[CUSTOMER], np.arange(END + 1)
for ax, key, window, title in [(top, "payments", DAY, "payments in the last 24 hours"),
                               (middle, "calls", WEEK, "calls to the bank in the last 7 days")]:
    ax.step(hours / 24, count(c[key], hours, window), where="post")
    ax.axvline(c["t"] / 24, color="C7" if c["fraud"] else "0.5")
    ax.axvspan(c["t"] / 24, END / 24, color="C3", alpha=0.1)
    for name, size, color, label in [("as seen live", 11, "C2", "live system"),
                                     (JOIN, 7, "C6", "training table")]:
        t = JOINS[name](c)
        ax.plot(t / 24, count(c[key], t, window), "o", ms=size, color=color, label=label)
    ax.set(title=title, ylabel="count")
middle.set_xlabel("day (shaded: the future, seen from the event)")
top.legend(loc="upper left")

x = np.arange(3)
for shift, key, color in [(-0.2, "test", "C6"), (0.2, "production", "C2")]:
    bars = bottom.bar(x + shift, [r[key] for r in results.values()], 0.38, color=color, label=f"AUC in {key}")
    bottom.bar_label(bars, fmt="%.2f", fontsize=9)
bottom.axhline(0.5, color="k", ls="--", lw=1, label="guessing")
bottom.set_xticks(x, [f"[{n}]" if n == JOIN else n for n in results])
bottom.set(title="three ways to build the training table", ylim=(0, 1.2))
bottom.legend(ncols=3, loc="upper center")

print(f"{'training table':<16}{'AUC test':>9}{'AUC live':>9}{'skew':>7}   weights (payments, calls)")
for name, r in results.items():
    weights = ", ".join(f"{v:.2f}" for v in r["weights"])
    print(f"{name:<16}{r['test']:>9.3f}{r['production']:>9.3f}{r['skew']:>7.0%}   {weights}")
plt.show()
