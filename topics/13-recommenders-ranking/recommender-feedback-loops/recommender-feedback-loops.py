"""Feedback loops in a recommender: retraining on the clicks it caused.

Six taste groups of users, 120 items. Each round every user sees a slate of 5 items, clicks with the
true probability, and the model is retrained on all logged clicks. Compares the naive loop, a
popularity-weighted loop, and exploration with inverse propensity scoring (IPS).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPS = 0.0            # exploration rate: share of users who get a random slate
POP_WEIGHT = 0.0     # weight of the global click rate in every group's score (0 ... 1)
ESTIMATOR = "naive"  # "naive" (clicks per user) or "ips" (clicks divided by the chance of being shown)
SEED = 1
G, NU, M, K, T = 6, 100, 120, 5, 60   # groups, users per group, items, slate length, rounds


def make_world(rng):
    theta = 2 * np.pi * np.arange(G) / G                    # group tastes on a circle
    phi, quality = 2 * np.pi * rng.random(M), rng.standard_normal(M)
    p = 1 / (1 + np.exp(-(-2.5 + 2.2 * np.cos(theta[:, None] - phi[None, :]) + 0.8 * quality)))
    best = np.argsort(-p, axis=1)[:, :K]
    oracle = np.take_along_axis(p, best, axis=1).mean()     # utility of the best possible slates
    return phi, p, best, oracle


def gini(e):
    s = np.sort(e)
    n = len(s)
    return np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / (n * s.sum())


def simulate(p, oracle, eps, w, estimator, rng):
    clicks = np.zeros((G, M))      # raw click counts per group and item
    ips = np.zeros((G, M))         # clicks divided by the propensity of the impression
    hist = []
    for t in range(T):
        e = 1.0 if t == 0 else eps                  # round 0: nobody has clicked yet, all slates random
        if t == 0:
            top = np.zeros((G, K), dtype=int)
        else:
            a = (ips if estimator == "ips" else clicks) / (NU * t)   # what the model believes
            score = (1 - w) * a + w * a.mean(axis=0)                # popularity: the average over groups
            top = np.argsort(-score, axis=1)[:, :K]
        expo, util = np.zeros(M), 0.0
        for g in range(G):
            in_top = np.zeros(M)
            if t > 0:
                in_top[top[g]] = 1
            pi = (1 - e) * in_top + e * K / M                       # chance that an item is on a user's slate
            for _ in range(NU):
                slate = rng.choice(M, K, replace=False) if rng.random() < e else top[g]
                c = rng.random(K) < p[g, slate]
                clicks[g, slate] += c
                ips[g, slate] += c / pi[slate]
                expo[slate] += 1
                util += p[g, slate].sum()
        hist.append((util / (G * NU * K) / oracle, np.mean(expo > 0), gini(expo)))
    return np.array(hist), expo


rng = np.random.default_rng(SEED)
phi, p, best, oracle = make_world(rng)
runs = {"page knobs": (EPS, POP_WEIGHT, ESTIMATOR), "popularity weight 1": (0.0, 1.0, "naive"),
        "explore 10% + IPS": (0.1, 0.0, "ips")}
res = {name: simulate(p, oracle, *cfg, np.random.default_rng(SEED + 1)) for name, cfg in runs.items()}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for k, (name, (h, _)) in enumerate(res.items()):
    ax1.plot(np.arange(1, T + 1), h[:, 0], color=f"C{k}", lw=2, label=f"{name}: utility")
ax1.plot(np.arange(1, T + 1), res["page knobs"][0][:, 2], "k--", lw=1.2, label="page knobs: exposure Gini")
ax1.set(xlabel="retraining round", ylabel="share", ylim=(0, 1), title="Utility vs. best possible slates")
ax1.legend(fontsize=8, loc="lower right")
expo = res["page knobs"][1]
is_best = np.isin(np.arange(M), best)
deg = np.degrees(phi)
ax2.bar(deg[is_best], expo[is_best] / expo.sum(), width=2.2, color="C2", label="in some group's best 5")
ax2.bar(deg[~is_best], expo[~is_best] / expo.sum(), width=2.2, color="C1", label="not among the best")
ax2.set(xlabel="item taste (position on the circle, °)", ylabel="share of impressions", xlim=(0, 360),
        title="Exposure in the last round (page knobs)")
ax2.legend(fontsize=8)

for name, (h, expo) in res.items():
    print(f"{name:22s} utility (last 10 rounds) {h[-10:, 0].mean():.1%}   coverage {h[-1, 1]:.0%}   "
          f"exposure Gini {h[-1, 2]:.2f}")
plt.show()
