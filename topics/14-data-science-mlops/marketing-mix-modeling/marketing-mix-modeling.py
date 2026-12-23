"""Marketing mix modeling: adstock, Hill saturation, a grid-searched regression and a budget split.

Simulates three years of weekly sales driven by TV, search and social, fits the model back and uses the fitted
response curves to find the best split of the same weekly budget.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TV_DECAY = 0.6        # true TV carry-over lambda (page: 0 ... 0.9)
SATURATION = 1.0      # scales every true half-saturation point (0.3 ... 3)
SEASON_AMP = 50       # seasonal swing of the baseline in k USD (0 ... 100)
SPEND_CORR = 0.3      # correlation of spend between channels (0 ... 0.95)
LIFT_PRIORS = False   # add priors from lift tests (experiments)
MODEL_SEASON = True   # the model includes seasonal terms
SEED = 2             # the numpy draws differ from the page's; 2 gives a typical data set

T, NOISE, HN = 156, 12.0, 1.5
CH = ["TV", "search", "social"]
MEAN = np.array([40.0, 20.0, 12.0])        # average weekly spend (k USD)
BETA = np.array([100.0, 60.0, 90.0])       # maximum weekly effect
KM0 = np.array([0.5, 1.0, 2.5])            # half-saturation / average spend: TV saturated, social not
LAM = np.array([TV_DECAY, 0.1, 0.3])
LGRID, KGRID = np.arange(10) / 10, [0.5, 0.6, 0.7, 0.85, 1, 1.2, 1.4, 1.7, 2, 2.4, 2.8, 3.4, 4]
rng = np.random.default_rng(SEED)


def adstock(x, lam):
    """a_t = (1 - lam) x_t + lam a_{t-1}: a memory that keeps a steady spend at the same level."""
    a, out = x[0], np.empty_like(x)
    for t, v in enumerate(x):
        a = out[t] = (1 - lam) * v + lam * a
    return out


def hill(x, K):
    r = (np.maximum(x, 0) / K) ** HN
    return r / (1 + r)


def ar1(n):
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = 0.7 * z[t - 1] + rng.normal()
    return (z - z.mean()) / z.std()


# --- simulate ------------------------------------------------------------
t = np.arange(T)
season = np.sin(2 * np.pi * t / 52)
common = 0.6 * np.sqrt(2) * season + 0.8 * ar1(T)          # marketers spend more in high season
common = (common - common.mean()) / common.std()
spend = []
for c in range(3):
    z = np.sqrt(SPEND_CORR) * common + np.sqrt(1 - SPEND_CORR) * ar1(T)
    x = np.exp(0.7 * z) * ((z > -0.4) if c == 0 else 1)     # TV is off in its low weeks (flighting)
    spend.append(x * MEAN[c] / x.mean())
spend = np.array(spend)
K_true = MEAN * KM0 * SATURATION
effect = np.array([BETA[c] * hill(adstock(spend[c], LAM[c]), K_true[c]) for c in range(3)])
sales = 400 + 0.3 * t + SEASON_AMP * season + effect.sum(0) + rng.normal(0, NOISE, T)
true_contrib = effect.sum(1)
lift = true_contrib * (1 + 0.1 * rng.normal(size=3)), 0.2 * true_contrib   # experiments: mean, SD

# --- fit -----------------------------------------------------------------
controls = [np.ones(T), t / T] + ([f(2 * np.pi * h * t / 52) for h in (1, 2) for f in (np.sin, np.cos)]
                                  if MODEL_SEASON else [])
nC = len(controls)


def fit_linear(media):
    """Least squares (plus Gaussian priors on each channel's total effect); effects >= 0 by an active set."""
    X = np.column_stack(controls + media)
    A, b = X.T @ X / NOISE ** 2, X.T @ sales / NOISE ** 2
    if LIFT_PRIORS:
        for c in range(3):
            H = media[c].sum(); m, s = lift[0][c] / H, lift[1][c] / H
            A[nC + c, nC + c] += 1 / s ** 2; b[nC + c] += m / s ** 2
    active = np.arange(X.shape[1])
    for _ in range(4):
        beta = np.zeros(X.shape[1])
        beta[active] = np.linalg.solve(A[np.ix_(active, active)] + 1e-9 * np.eye(len(active)), b[active])
        neg = [i for i in active if i >= nC and beta[i] < 0]
        if not neg:
            break
        active = np.array([i for i in active if i not in neg])
    sse = np.sum((X @ beta - sales) ** 2) / NOISE ** 2
    contrib = np.array([beta[nC + c] * media[c].sum() for c in range(3)])
    penalty = np.sum(((contrib - lift[0]) / lift[1]) ** 2) if LIFT_PRIORS else 0.0
    return sse + penalty, beta, contrib


lam, km = [0.5] * 3, [1.0] * 3
for _ in range(3):                                          # coordinate search over carry-over and half-saturation
    for c in range(3):
        best = None
        for l in LGRID:
            for k in KGRID:
                L2, K2 = lam.copy(), km.copy(); L2[c], K2[c] = l, k
                media = [hill(adstock(spend[i], L2[i]), MEAN[i] * K2[i]) for i in range(3)]
                score, beta, contrib = fit_linear(media)
                if best is None or score < best[0]:
                    best = (score, l, k, beta, contrib, media)
        lam[c], km[c] = best[1], best[2]
_, _, _, beta, contrib, media = best
K_fit, b_fit = MEAN * np.array(km), beta[nC:]


def response(b, K, s):
    return sum(b[c] * hill(s[c], K[c]) for c in range(3))


def best_split(b, K, total):
    """Try every split in 1% steps (S-shaped curves defeat greedy marginal steps)."""
    splits = [(a, c, 100 - a - c) for a in range(101) for c in range(101 - a)]
    return max((np.array(s) * total / 100 for s in splits), key=lambda s: response(b, K, s))


opt_fit, opt_true = best_split(b_fit, K_fit, MEAN.sum()), best_split(BETA, K_true, MEAN.sum())
gain = lambda s: response(BETA, K_true, s) - response(BETA, K_true, MEAN)

# --- draw ----------------------------------------------------------------
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", gridspec_kw={"width_ratios": [2, 1, 1.3]})
X = np.column_stack(controls + media)
base = X[:, :nC] @ beta[:nC]
layers = [base] + [media[c] * b_fit[c] for c in range(3)]
a1.stackplot(t, *layers, colors=["0.85", "C0", "C1", "C2"], labels=["baseline + trend + season"] + CH)
a1.plot(t, sales, "k.", ms=3, label="actual sales")
a1.set(ylim=(base.min() - 40, sales.max() * 1.04), xlabel="week", ylabel="sales (k USD)", title="fitted decomposition")
a1.legend(fontsize=8, ncol=3, loc="upper left")
x = np.arange(3)
a2.bar(x - 0.18, true_contrib, 0.36, color=["C0", "C1", "C2"], alpha=0.35, label="true")
a2.bar(x + 0.18, contrib, 0.36, color=["C0", "C1", "C2"], label="model")
a2.set_xticks(x, CH); a2.set(ylabel="3-year effect (k USD)", title="channel contributions"); a2.legend()
s = np.linspace(0, 100, 200)
for c in range(3):
    a3.plot(s, BETA[c] * hill(s, K_true[c]), f"C{c}--", lw=1.2)
    a3.plot(s, b_fit[c] * hill(s, K_fit[c]), f"C{c}-", lw=2, label=CH[c])
    a3.plot(MEAN[c], b_fit[c] * hill(MEAN[c], K_fit[c]), "o", mfc="none", mec=f"C{c}", ms=8)
    a3.plot(opt_fit[c], b_fit[c] * hill(opt_fit[c], K_fit[c]), "o", color=f"C{c}", ms=7)
a3.set(xlabel="steady weekly spend (k USD)", ylabel="weekly effect", title="response: dashed true, ring today, dot best")
a3.legend()

print("fitted carry-over:", lam, " true:", LAM.tolist())
print("effect error TV/search/social:", np.round(contrib / true_contrib - 1, 2))
print(f"total media effect: model {contrib.sum():.0f} vs true {true_contrib.sum():.0f} k USD")
print("weekly split today -> model's best:", MEAN.round().tolist(), "->", opt_fit.round().tolist())
print(f"true weekly gain: model's split {gain(opt_fit):.1f}, true best split {gain(opt_true):.1f} k USD")
plt.show()
