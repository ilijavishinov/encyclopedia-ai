"""Discrete choice: a conjoint survey, a plain logit fit, and the red-bus problem with nested logit.

Three e-bikes (City 40 km, Tour 70 km, Sport 100 km) and "no e-bike". Consumers differ in taste: lognormal
part-worths for range and price with spread SIGMA. A "red Tour" is the Tour in another colour; its random part is
strongly correlated with the Tour's (true nest parameter 0.2). We fit a plain logit to a simulated conjoint survey,
then compare its market shares, and those of a nested logit, with the true shares.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---
PRICES = [1200, 1800, 2600]    # City, Tour, Sport in euros
SIGMA = 0.3                    # spread of tastes between consumers, 0 .. 1.5
TWIN = True                    # add the red Tour (same range and price as the Tour)
LAM = 0.5                      # nested-logit lambda for {Tour, red Tour}; 1 = plain logit
SEED = 1

RANGES = [40, 70, 100]
C0, BR, AP, LAM_TRUE = 1.5, 0.6, 0.25, 0.2       # buy constant, mean part-worths per 10 km and per 100 euros
NC, RESP, TASKS = 3000, 300, 8
rng = np.random.default_rng(SEED)


def probs(V, nest=None, lam=1.0):
    """Choice probabilities; V has the alternatives along the last axis. nest = (i, j) shares a lambda."""
    V = np.asarray(V, float)
    if nest is None or lam >= 1:
        e = np.exp(V - V.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
    i, j = nest
    m = V.max(-1, keepdims=True)
    w = np.exp((V[..., [i, j]] - m) / lam)
    iv = lam * np.log(w.sum(-1, keepdims=True))                  # inclusive value of the nest (relative to m)
    e = np.exp(V - m)
    others = np.delete(e, [i, j], axis=-1).sum(-1, keepdims=True)
    pn = np.exp(iv) / (others + np.exp(iv))
    P = e / (others + np.exp(iv))
    P[..., [i, j]] = pn * w / w.sum(-1, keepdims=True)
    return P


def tastes(n, s):
    z = rng.normal(size=(n, 2))
    return BR * np.exp(s * z[:, 0] - s * s / 2), AP * np.exp(s * z[:, 1] - s * s / 2)


def market(prices, twin):
    r, p = list(RANGES), list(prices)
    if twin: r.append(RANGES[1]); p.append(prices[1])
    return np.array(r), np.array(p)                              # alternatives: City, Tour, Sport, [red Tour]; "none" is added


b_pop, a_pop = tastes(NC, SIGMA)


def true_shares(prices, twin):
    r, p = market(prices, twin)
    V = C0 + b_pop[:, None] * r / 10 - a_pop[:, None] * p / 100
    V = np.hstack([V, np.zeros((NC, 1))])
    return probs(V, (1, 3) if twin else None, LAM_TRUE).mean(0)


# conjoint survey: 3 random profiles + "none" per task, choices drawn from each respondent's own logit
RL, PL = np.array([40, 55, 70, 85, 100]), np.arange(1000, 3001, 250)
b_r, a_r = tastes(RESP, SIGMA)
r_t = RL[rng.integers(len(RL), size=(RESP, TASKS, 3))]
p_t = PL[rng.integers(len(PL), size=(RESP, TASKS, 3))]
X = np.stack([np.ones_like(r_t, float), r_t / 10, -p_t / 100], -1)         # features: buy, range, -price
X = np.concatenate([X, np.zeros((RESP, TASKS, 1, 3))], 2).reshape(-1, 4, 3)
Vt = (C0 + b_r[:, None, None] * r_t / 10 - a_r[:, None, None] * p_t / 100).reshape(-1, 3)
Pt = probs(np.hstack([Vt, np.zeros((len(Vt), 1))]))
y = (rng.random(len(Pt))[:, None] > Pt.cumsum(1)).sum(1)

# plain (conditional) logit by Newton's method
th = np.zeros(3)
for it in range(20):
    P = probs(X @ th)
    xb = (P[..., None] * X).sum(1)
    g = (X[np.arange(len(y)), y] - xb).sum(0)
    H = np.einsum("nj,njk,njl->kl", P, X, X) - xb.T @ xb
    step = np.linalg.solve(H, g); th += step
    if np.abs(step).max() < 1e-10: break
cov = np.linalg.inv(H)
c, b, a = th
grad = np.array([0, 100 / a, -100 * b / a**2])
print(f"part-worths: buy {c:.3f}, per 10 km {b:.3f} ± {np.sqrt(cov[1, 1]):.3f} (true mean {BR}), "
      f"per 100 euros {a:.3f} ± {np.sqrt(cov[2, 2]):.3f} (true mean {AP})")
print(f"willingness to pay for +10 km: {100 * b / a:.0f} ± {np.sqrt(grad @ cov @ grad):.0f} euros "
      f"(median consumer {100 * BR / AP:.0f}, mean {100 * BR / AP * np.exp(SIGMA**2):.0f})")


def model_shares(prices, twin, lam):
    r, p = market(prices, twin)
    V = np.append(c + b * r / 10 - a * p / 100, 0.0)
    return probs(V, (1, 3) if twin else None, lam)


names = ["City", "Tour", "Sport"] + (["red Tour"] if TWIN else []) + ["no e-bike"]
T0, M0 = true_shares(PRICES, False), model_shares(PRICES, False, 1)
T, M, N = true_shares(PRICES, TWIN), model_shares(PRICES, TWIN, 1), model_shares(PRICES, TWIN, LAM)
fam = lambda s: s[1] + (s[3] if TWIN else 0)
for lab, S in [("truth", T), ("plain logit", M), (f"nested logit (lambda {LAM})", N)]:
    print(f"{lab:26s}", "  ".join(f"{n} {v:.1%}" for n, v in zip(names, S)), f"| Tour family {fam(S):.1%}")
print(f"Tour alone before the twin: truth {T0[1]:.1%}, logit {M0[1]:.1%}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
x = np.arange(len(names))
for k, (lab, S) in enumerate([("truth", T), ("plain logit", M), ("nested logit", N)]):
    a1.bar(x + (k - 1) * 0.27, S, 0.27, label=lab)
a1.set(xticks=x, xticklabels=names, ylabel="market share", title=f"shares (taste spread {SIGMA})")
a1.legend()
grid = np.linspace(800, 3500, 40)
curve = lambda f: [fam(f([PRICES[0], pb, PRICES[2]])) for pb in grid]
a2.plot(grid, curve(lambda pr: true_shares(pr, TWIN)), label="truth")
a2.plot(grid, curve(lambda pr: model_shares(pr, TWIN, 1)), label="plain logit")
a2.plot(grid, curve(lambda pr: model_shares(pr, TWIN, LAM)), "--", label="nested logit")
a2.axvline(PRICES[1], color="grey", lw=0.8, ls=":")
a2.set(xlabel="price of the Tour (euros)", ylabel="Tour family share", title="demand for the Tour")
a2.legend()
plt.show()
