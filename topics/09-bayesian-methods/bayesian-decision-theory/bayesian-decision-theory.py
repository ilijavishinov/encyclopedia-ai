"""Bayesian decision theory: one posterior under four losses, then the value of a survey before buying it.

Part 1 computes the posterior expected loss of every action for squared, absolute, 0-1 and asymmetric loss
and finds each Bayes action. Part 2 is the drilling decision: Bayes versus maximin, EVPI and EVSI.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
POST = "skew"      # "skew", "bimodal" or "normal"
K = 3              # asymmetric loss: guessing too low costs K times as much as too high
EPS = 0.25         # 0-1 loss: a miss by more than EPS costs 1
PRIOR = 0.35       # prior probability of oil
BIG = 90           # payoff of drilling if there is oil
ACC = 0.8          # survey accuracy (the same in both states)
COST = 5           # price of the survey

# --- part 1: posterior on a grid -----------------------------------------
th = np.linspace(0, 10, 2001)
npdf = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
dens = {"skew": th * np.exp(-th / 1.5),
        "bimodal": 0.6 * npdf(th, 2, 0.6) + 0.4 * npdf(th, 6, 1),
        "normal": npdf(th, 5, 1.2)}[POST]
p = dens / np.trapezoid(dens, th)
cdf = np.concatenate([[0], np.cumsum((p[1:] + p[:-1]) / 2 * np.diff(th))])
mean, median, mode = np.trapezoid(th * p, th), np.interp(0.5, cdf, th), th[p.argmax()]
qk = np.interp(K / (K + 1), cdf, th)

acts = np.linspace(0, 10, 1001)
D = acts[:, None] - th[None, :]                                      # a - theta for every action and theta
losses = {"squared": D ** 2, "absolute": np.abs(D), f"0-1 (miss > {EPS})": (np.abs(D) > EPS) * 1.0,
          f"asymmetric (k = {K:g})": np.where(D < 0, -K * D, D)}
rho = {name: np.trapezoid(Lm * p[None, :], th, axis=1) for name, Lm in losses.items()}   # posterior expected loss
best = {name: acts[r.argmin()] for name, r in rho.items()}

print(f"posterior '{POST}': mean {mean:.2f}, median {median:.2f}, mode {mode:.2f}, {100 * K / (K + 1):.0f}% quantile {qk:.2f}")
for name, a in best.items():
    print(f"  Bayes action under {name:22s} {a:.2f}   expected loss {rho[name].min():.3f}")

# --- part 2: drill, take a partner or sell? --------------------------------
U = np.array([[BIG, -40], [50, 0], [10, 10]], float)              # rows: actions; columns: oil, dry
names = ["drill", "take a partner", "sell the rights"]


def value(q, acc=ACC):
    prior = np.array([q, 1 - q])
    v0 = (U @ prior).max()                                         # best action now
    vpi = prior @ U.max(axis=0)                                    # best action state by state
    like = np.array([[acc, 1 - acc], [1 - acc, acc]])              # rows: survey says oil / dry; columns: true state
    joint = like * prior                                           # P(result, state)
    vt = sum((U @ joint[r]).max() for r in range(2))               # decide after each result, then average
    return v0, vpi, vt


v0, vpi, vt = value(PRIOR)
b, mm = (U @ [PRIOR, 1 - PRIOR]).argmax(), U.min(axis=1).argmax()
print(f"\nprior {PRIOR}: Bayes action {names[b]} ({v0:.1f}); "
      f"maximin action {names[mm]} ({U[mm].min():.0f} whatever the prior)")
print(f"perfect information {vpi:.1f}: EVPI = {vpi - v0:.1f}")
for r, say in enumerate(["oil", "dry"]):
    j = np.array([[ACC, 1 - ACC], [1 - ACC, ACC]])[r] * [PRIOR, 1 - PRIOR]
    print(f"  survey says {say} (probability {j.sum():.2f}): P(oil) = {j[0] / j.sum():.2f}, "
          f"best action {names[(U @ j).argmax()]}")
print(f"with the survey {vt:.1f}: EVSI = {vt - v0:.1f}; minus the price {COST}: {vt - v0 - COST:+.1f} -> "
      + ("buy it" if vt - v0 > COST else "do not buy it"))
qs = np.linspace(0, 1, 1001)
V = np.array([value(q) for q in qs])
ok = qs[V[:, 2] - V[:, 0] > COST]
print("the survey is worth its price for priors " + (f"from {ok.min():.3f} to {ok.max():.3f}" if ok.size else "nowhere"))

# --- figure ----------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
ax[0].fill_between(th, p, alpha=0.2); ax[0].plot(th, p, lw=2, label="posterior")
marks = [("mean", mean), ("median", median), ("mode", mode), (f"{100 * K / (K + 1):.0f}% quantile", qk)]
for (lab, x), c in zip(marks, ["C1", "C2", "C6", "C3"]):
    ax[0].axvline(x, color=c, ls="--", lw=1.5, label=f"{lab} {x:.2f}")
ax[0].set(xlabel="theta", ylabel="p(theta | x)", title="one posterior, four summaries"); ax[0].legend(fontsize=8)

for (name, r), c in zip(rho.items(), ["C1", "C2", "C6", "C3"]):
    ax[1].plot(acts, r / r.max(), color=c, lw=2, label=f"{name}: best {best[name]:.2f}")
    ax[1].plot(best[name], r.min() / r.max(), "o", color=c)
ax[1].set(xlabel="action a", ylabel="expected loss / its maximum", title="posterior expected loss"); ax[1].legend(fontsize=8)

for i, c in enumerate(["C0", "C1", "C2"]):
    ax[2].plot(qs, U[i, 0] * qs + U[i, 1] * (1 - qs), color=c, lw=1.2, label=names[i])
ax[2].plot(qs, V[:, 0], color="k", lw=2.5, label="best action now (Bayes)")
ax[2].plot(qs, V[:, 1], "--", color="C6", lw=2, label="with perfect information")
ax[2].plot(qs, V[:, 2] - COST, ":", color="C3", lw=2.2, label=f"with the survey, minus {COST}")
ax[2].axvline(PRIOR, color="0.6", lw=1)
ax[2].set(xlabel="prior probability of oil", ylabel="expected payoff",
          title=f"EVPI {vpi - v0:.1f}, EVSI {vt - v0:.1f} at p = {PRIOR}")
ax[2].legend(fontsize=8)
plt.show()
