"""LLM routing & model cascades: cost against accuracy for a router, a cascade and an oracle.

Simulates queries of varying difficulty for a small and a large model, then sweeps the threshold of a router
(decides before answering) and of a cascade (small model first, a judge scores the answer, escalate when unsure).
NumPy draws different random numbers from the page, so the printed values differ from the lab's by a few points
(the shapes and the ranking of the designs are the same).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODE = "router"   # current design: "router" or "cascade"
TAU = 0.5         # threshold, 0 .. 1
QUALITY = 0.7     # router / judge quality, 0 .. 1
RATIO = 20        # price of the large model in units of the small one: 5, 20 or 100
N = 2000          # queries
SEED = 1
K, TH_SMALL, TH_LARGE = 1.6, 0.0, 1.4   # chance of a good answer = sigmoid(K (skill - difficulty))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


rng = np.random.default_rng(SEED)
z = rng.standard_normal(N)                       # hidden difficulty
eps = rng.standard_normal(N)                     # the router's reading error
p_small, p_large = sigmoid(K * (TH_SMALL - z)), sigmoid(K * (TH_LARGE - z))
ok_small, ok_large = rng.random(N) < p_small, rng.random(N) < p_large   # independent mistakes given z


def scores(quality):
    """Router score from a noisy reading of z; the judge also sees whether the small answer is right."""
    sd = 0.2 + 1.8 * (1 - quality)
    logit = K * (TH_SMALL - (z + sd * eps))
    return sigmoid(logit), sigmoid(logit + 1.2 * quality * np.where(ok_small, 1, -1))


def evaluate(tau, mode, s, g, rho=RATIO):
    """Accuracy, cost (always large = 1) and share of queries that reach the large model."""
    keep = (s if mode == "router" else g) >= tau
    acc = np.where(keep, ok_small, ok_large).mean()
    up = 1 - keep.mean()
    cost = ((1 - up) + up * rho) / rho if mode == "router" else (1 + up * rho) / rho
    return acc, cost, up


s, g = scores(QUALITY)
taus = np.linspace(0, 1, 101)
curves = {m: np.array([evaluate(t, m, s, g) for t in taus]) for m in ("router", "cascade")}
acc_s, acc_l = ok_small.mean(), ok_large.mean()
oracle_acc = (ok_small | ok_large).mean()
oracle_cost = (ok_small.mean() + (~ok_small).mean() * RATIO) / RATIO
acc, cost, up = evaluate(TAU, MODE, s, g)
pgr = (acc - acc_s) / (acc_l - acc_s)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
ax1.plot([1 / RATIO, 1], [acc_s, acc_l], "--", color="0.6", label="random mix of small and large")
ax1.plot(curves["router"][:, 1], curves["router"][:, 0], color="C6", lw=2.2, label="router, τ from 0 to 1")
ax1.plot(curves["cascade"][:, 1], curves["cascade"][:, 0], color="C2", lw=2.2, label="cascade, τ from 0 to 1")
ax1.plot(1 / RATIO, acc_s, "o", color="C0", ms=8, label="always small")
ax1.plot(1, acc_l, "o", color="C1", ms=8, label="always large")
ax1.plot(oracle_cost, oracle_acc, "o", color="C7", ms=8, label="oracle")
ax1.plot(cost, acc, "o", mfc="none", mec="k", ms=13, mew=1.5, label=f"current: {MODE}, τ = {TAU}")
ax1.set(xlabel="cost per query (always large = 1)", ylabel="accuracy", title="Cost–quality frontier")
ax1.legend(fontsize=8, loc="lower right")

# how the decision depends on the hidden difficulty
edges = np.linspace(-3, 3, 25)
mid = (edges[:-1] + edges[1:]) / 2
score = s if MODE == "router" else g
b = np.digitize(z, edges) - 1
share = [np.mean(score[b == k] < TAU) if np.any(b == k) else 0 for k in range(24)]
ax2.bar(mid, share, width=0.9 * (edges[1] - edges[0]), color="C6" if MODE == "router" else "C2", alpha=0.4,
        label="share sent to the large model" if MODE == "router" else "share escalated")
zz = np.linspace(-3, 3, 200)
ax2.plot(zz, sigmoid(K * (TH_SMALL - zz)), color="C0", lw=2, label="small model answers well")
ax2.plot(zz, sigmoid(K * (TH_LARGE - zz)), color="C1", lw=2, label="large model answers well")
ax2.set(xlabel="hidden difficulty z", ylabel="chance / share", title="Who answers which query")
ax2.legend(fontsize=8)

print(f"always small {acc_s:.1%}, always large {acc_l:.1%}, oracle {oracle_acc:.1%} at cost {oracle_cost:.0%}")
print(f"{MODE} at tau = {TAU}: accuracy {acc:.1%}, cost {cost:.0%} of always-large, "
      f"{up:.0%} of queries reach the large model, gap recovered {pgr:.0%}")
for m in ("router", "cascade"):
    c = curves[m]
    pg = (c[:, 0] - acc_s) / (acc_l - acc_s)
    print(f"{m}: large-model share needed to recover half the gap = {c[pg >= 0.5, 2].min():.0%}")
plt.show()
