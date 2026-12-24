"""Customer retention & lifetime value: cohort tables, the shifted-beta-geometric model and BG/NBD.

Top row: simulated subscription cohorts, the sBG fitted to the cohort table, and three-year customer value against
the truth and a constant-retention shortcut. Bottom row: simulated store customers, BG/NBD fitted on a calibration
period, P(alive) from recency and frequency, and the forecast of later purchases. Both modes of the page in one figure.
NumPy's random numbers differ from the page's, so the values differ from the lab's by a few percent.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1

# --- knobs (same as on the page) ---------------------------------------
MIX = 0.2         # promo share of the newest cohort (the first cohort has 20%), 0 .. 0.9
WINDOW = 12       # observation window in months (store: 4 * WINDOW weeks of calibration), 6 .. 24
SEED = 1
MARGIN, DISC, HORIZON = 10, 0.01, 36          # per month, monthly discount, months of value
REG, PROMO, COHORT = (1, 12), (1.5, 3), 500   # Beta(alpha, beta) of the monthly churn chance per segment
BG_TRUE, N_STORE, T_END = dict(r=0.25, alpha=4, a=0.8, b=2.5), 2000, 104
rng = np.random.default_rng(SEED)


def sbg_surv(al, be, t):
    return np.exp(betaln(al, be + t) - betaln(al, be))


def sbg_pmf(al, be, t):
    return np.exp(betaln(al + 1, be + t - 1) - betaln(al, be))


# ---------- subscriptions ----------
cohorts = []
for c in range(WINDOW):
    share = 0.2 + (MIX - 0.2) * c / max(1, WINDOW - 1)
    w = WINDOW - c
    promo = rng.random(COHORT) < share
    theta = np.where(promo, rng.beta(*PROMO, COHORT), rng.beta(*REG, COHORT))
    life = rng.geometric(theta)                             # month in which each customer cancels (1, 2, ...)
    alive = np.array([(life > t).sum() for t in range(w + 1)])
    churn = np.array([(life == t).sum() for t in range(w + 1)])
    cohorts.append((w, alive, churn))


def nll(par):
    al, be = np.exp(par)
    ll = 0.0
    for w, alive, churn in cohorts:
        t = np.arange(1, w + 1)
        ll += churn[1:] @ np.log(sbg_pmf(al, be, t)) + alive[w] * np.log(sbg_surv(al, be, w))
    return -ll


al, be = np.exp(minimize(nll, [0.0, 1.0], method="Nelder-Mead").x)
rbar = sum(a[1:].sum() for _, a, _ in cohorts) / sum(a[:-1].sum() for _, a, _ in cohorts)
ts = np.arange(HORIZON)
truth = MIX * sbg_surv(*PROMO, ts) + (1 - MIX) * sbg_surv(*REG, ts)
curves = {"truth": truth, "sBG": sbg_surv(al, be, ts), "constant retention": rbar ** ts}
clv = {k: MARGIN * np.sum(s / (1 + DISC) ** ts) for k, s in curves.items()}
blend = [sum(a[t] for w, a, _ in cohorts if w >= t) / (COHORT * sum(w >= t for w, _, _ in cohorts))
         for t in range(WINDOW + 1)]

# ---------- store purchases ----------
tc = 4 * WINDOW
lam = rng.gamma(BG_TRUE["r"], 1 / BG_TRUE["alpha"], N_STORE)
drop = rng.beta(BG_TRUE["a"], BG_TRUE["b"], N_STORE)
times = []
for l, p in zip(lam, drop):
    t, ts_i = 0.0, []
    while True:
        t += rng.exponential(1 / l)
        if t > T_END:
            break
        ts_i.append(t)
        if rng.random() < p:        # after each repeat purchase the customer may silently leave
            break
    times.append(np.array(ts_i))
x = np.array([np.sum(s <= tc) for s in times])
tx = np.array([s[s <= tc].max() if np.any(s <= tc) else 0.0 for s in times])
hold = np.array([np.sum(s > tc) for s in times])


def bg_nll(par):
    r, a_, a, b = np.exp(par)
    g = gammaln(r + x) - gammaln(r) + r * np.log(a_)
    t1 = betaln(a, b + x) - betaln(a, b) + g - (r + x) * np.log(a_ + tc)
    t2 = np.where(x > 0, betaln(a + 1, np.maximum(b + x - 1, 1e-9)) - betaln(a, b) + g
                  - (r + x) * np.log(a_ + tx), -np.inf)
    return -np.sum(np.logaddexp(t1, t2))


r, alpha, a, b = np.exp(minimize(bg_nll, np.log([0.5, 5, 1, 2]), method="Nelder-Mead",
                                 options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8)).x)
p_alive = np.where(x > 0, 1 / (1 + (a / np.maximum(b + x - 1, 1e-9)) * ((alpha + tc) / (alpha + tx)) ** (r + x)), 1.0)
h = T_END - tc
cond = ((a + b + x - 1) / (a - 1)) * (1 - ((alpha + tc) / (alpha + tc + h)) ** (r + x)
                                      * hyp2f1(r + x, b + x, a + b + x - 1, h / (alpha + tc + h))) * p_alive
weeks = np.arange(T_END + 1)
actual = np.array([sum(np.sum(s <= w) for s in times) for w in weeks])
expected = N_STORE * (a + b - 1) / (a - 1) * (1 - (alpha / (alpha + weeks)) ** r
                                               * hyp2f1(r, b, a + b - 1, weeks / (alpha + weeks)))

fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
table = np.full((WINDOW, WINDOW + 1), np.nan)
for c, (w, alive, _) in enumerate(cohorts):
    table[c, : w + 1] = alive / COHORT
ax[0, 0].imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax[0, 0].set(xlabel="months since joining", ylabel="cohort", title="Share still subscribed")
ax[0, 0].grid(False)
for k, (name, s) in enumerate(curves.items()):
    ax[0, 1].plot(ts, s, color=["k", "C2", "C3"][k], ls="--" if k == 2 else "-", lw=2, label=f"{name} (CLV {clv[name]:.1f})")
ax[0, 1].plot(range(WINDOW + 1), blend, "o", color="C0", ms=4, label="pooled observed curve")
ax[0, 1].axvline(WINDOW, color="0.6", ls=":")
ax[0, 1].set(xlabel="months since joining", ylabel="still subscribed", title="A new customer like the newest cohort")
ax[0, 1].legend(fontsize=8)
sc = ax[1, 0].scatter(tx, x, c=p_alive, cmap="coolwarm", s=8, vmin=0, vmax=1)
fig.colorbar(sc, ax=ax[1, 0], label="P(alive)")
ax[1, 0].set(xlabel="week of the last purchase (recency)", ylabel="repeat purchases (frequency)", title="BG/NBD P(alive)")
ax[1, 1].plot(weeks, actual, "k", lw=2, label="actual (simulated)")
ax[1, 1].plot(weeks, expected, color="C2", lw=2, label="BG/NBD")
ax[1, 1].plot(weeks, x.sum() / tc * weeks, "--", color="C3", label="naive: calibration rate continues")
ax[1, 1].axvline(tc, color="0.6", ls=":")
ax[1, 1].set(xlabel="week", ylabel="cumulative repeat purchases", title="Store purchases")
ax[1, 1].legend(fontsize=8)

print(f"sBG fit: alpha = {al:.2f}, beta = {be:.2f}; retention month 1 -> 12: {be / (al + be):.0%} -> "
      f"{(be + 11) / (al + be + 11):.0%}; pooled average {rbar:.1%}")
print("three-year value of a new customer: " + ", ".join(f"{k} {v:.1f}" for k, v in clv.items()))
print(f"BG/NBD fit: r = {r:.2f}, alpha = {alpha:.2f}, a = {a:.2f}, b = {b:.2f} (true 0.25, 4, 0.8, 2.5)")
print(f"holdout {h} weeks: actual {hold.sum()}, BG/NBD {cond.sum():.0f}, naive {np.sum(x / tc * h):.0f}; "
      f"P(alive) < 0.5 for {np.mean(p_alive < 0.5):.0%} of customers")
plt.show()
